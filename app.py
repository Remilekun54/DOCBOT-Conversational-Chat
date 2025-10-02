import streamlit as st
from doc_processor import DocumentProcessor
import logging
import json
import base64
from io import StringIO
import time 
import random # Added for potential future jitter, but mainly used for clean sleep

# Configure logging
logging.basicConfig(level=logging.INFO)

# --- Streamlit Session State Initialization (Critical for Conversation) ---
# Initialize chat history
if "messages" not in st.session_state:
    # Initial welcome message from the model
    st.session_state.messages = [] 

# Initialize the RAG chain (where the document embeddings and memory are stored)
if "conversational_chain" not in st.session_state:
    st.session_state.conversational_chain = None

# Initialize API key storage for persistence
if "gemini_api_key" not in st.session_state:
    st.session_state.gemini_api_key = ""

# --- Helper Functions for History Management and UI ---

def set_sidebar_style():
    """Injects CSS for custom button styling, full-height sidebar, and proper chat input spacing."""
    st.markdown(
        """
        <style>
        /* Compact and style the buttons */
        .stButton>button {
            width: 100%;
            border-radius: 8px;
            border: 1px solid #4B4B4B;
            background-color: #383838;
            color: white;
            padding: 8px 12px;
            font-size: 14px;
            font-weight: 600;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            transition: all 0.2s ease-in-out;
        }
        .stButton>button:hover {
            background-color: #555555;
            border-color: #7A7A7A;
            transform: translateY(-1px);
            box-shadow: 0 6px 8px rgba(0, 0, 0, 0.15);
        }
        
        /* Style for file uploaders and inputs */
        .stFileUploader, .stTextInput {
            margin-top: 10px;
            margin-bottom: 10px;
        }

        /* ------------------------------------------------ */
        /* CORRECTION 1: Make sidebar full height and remove margin/padding */
        /* ------------------------------------------------ */
        [data-testid="stSidebar"] {
            height: 100vh !important; /* Force full height */
            min-height: 100vh !important;
            margin: 0 !important; /* Remove outer margin */
            padding: 0 !important; /* Remove outer padding */
        }
        [data-testid="stSidebarContent"] {
            padding: 1.5rem;
            background-color: #f0f2f6; /* Lighter background for sidebar */
        }
        
        /* ------------------------------------------------ */
        /* CORRECTION 2: Fix chat input clipping */
        /* ------------------------------------------------ */
        /* This ensures the scrollable content has enough space at the bottom 
           so the last messages are not hidden under the fixed chat input. */
        .main {
            padding-bottom: 90px; /* Increased padding to clear the chat input box (~70px height + margin) */
        }
        /* Remove the previous aggressive margin-bottom from the app container */
        .stApp {
            margin-bottom: 0 !important; 
        }

        /* Ensure the fixed chat input is correctly positioned relative to the main content width */
        [data-testid="stChatInput"] {
            /* Let Streamlit manage fixed position, but we ensure content space */
            padding-left: 0; 
            padding-right: 0;
            margin: 0; 
        }

        </style>
        """,
        unsafe_allow_html=True
    )

def save_chat_history(messages):
    """
    Triggers a local download of the current chat history as a JSON file.
    Uses an invisible download link element trick since st.download_button 
    requires a file/bytes input directly.
    """
    if not messages:
        st.warning("No conversation history to save!")
        return

    # Prepare data for saving
    history_data = {
        "timestamp": st.session_state.timestamp,
        "messages": messages
    }
    
    json_string = json.dumps(history_data, indent=2)
    b64 = base64.b64encode(json_string.encode()).decode()
    
    # Simple naming convention
    filename = f"DocBot_Chat_History_{st.session_state.timestamp}.json" 
    
    # Custom HTML to create and click an invisible download link
    href = f'<a href="data:file/json;base64,{b64}" download="{filename}" id="download_link">Download History</a>'
    
    # Inject script to click the hidden link
    st.markdown(href, unsafe_allow_html=True)
    st.markdown("""
        <script>
            document.getElementById('download_link').click();
            document.getElementById('download_link').remove(); 
        </script>
    """, unsafe_allow_html=True)
    st.success(f"Conversation saved locally as {filename}!")


def load_chat_history(uploaded_file):
    """
    Reads the uploaded JSON file and restores the chat history.
    """
    if uploaded_file is None:
        return

    try:
        # Read the file content
        stringio = StringIO(uploaded_file.getvalue().decode("utf-8"))
        data = json.load(stringio)
        
        # Validate structure
        if "messages" not in data or not isinstance(data["messages"], list):
            st.error("Invalid history file format. 'messages' key is missing or incorrect.")
            return

        # Restore messages
        st.session_state.messages = data["messages"]
        
        # Clear the RAG chain as the vector store needs to be rebuilt for the new document
        st.session_state.conversational_chain = None 
        
        st.success("Chat history loaded! Please re-upload and process the original document to continue the conversation.")
        # Rerun to update the main chat display with the loaded history
        st.experimental_rerun()

    except json.JSONDecodeError:
        st.error("Error: Could not decode JSON from the uploaded file.")
    except Exception as e:
        st.error(f"Error loading chat history: {str(e)}")


def setup_rag_chain(uploaded_file, api_key):
    """
    Handles the resource-intensive process of creating the DocumentProcessor
    and setting up the ConversationalRetrievalChain. Runs only once per document.
    """
    try:
        if not api_key:
            st.error("Please enter your Gemini API Key in the sidebar.")
            return

        # Initialize the processor and set up the chain
        doc_processor = DocumentProcessor(api_key)
        
        # The setup_conversational_chain is the resource-intensive step
        with st.spinner("Processing document and setting up the Gemini RAG model..."):
            st.session_state.conversational_chain = doc_processor.setup_conversational_chain(uploaded_file)
        
        st.success("Document processed and chatbot is ready! Ask your first question.")
        
        # Clear previous chat history and start the conversation if it was not loaded
        if not st.session_state.messages:
             st.session_state.messages = [{"role": "model", "content": "Hello! I've processed your document. What questions do you have?"}]
        else:
             st.session_state.messages.append({"role": "model", "content": "Document re-processed. Conversation resumed! What's next?"})

    except Exception as e:
        # Clear the chain on failure
        st.session_state.conversational_chain = None
        st.session_state.messages = []
        st.error(f"Error during document processing: {str(e)}. Please check your API key and file content.")
        logging.error(f"RAG setup failed: {e}")


def handle_user_query(prompt):
    """
    Handles sending the query to the established RAG chain and updating chat history.
    This runs for every turn of the conversation, implementing exponential backoff.
    """
    
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message immediately
    with st.chat_message("user"):
        st.markdown(prompt)

    # --- Start Retry Logic ---
    MAX_RETRIES = 4
    INITIAL_DELAY = 2  # seconds

    with st.chat_message("model"):
        status_placeholder = st.empty()
        status_placeholder.info("Thinking...")
        
        response = None
        final_error = None
        
        for attempt in range(MAX_RETRIES):
            try:
                chain = st.session_state.conversational_chain
                
                # Use the generate_response method with the existing chain
                response = DocumentProcessor(st.session_state.gemini_api_key).generate_response(chain, prompt)
                
                # If successful, break the loop
                break 
            
            except Exception as e:
                final_error = str(e)
                logging.error(f"Attempt {attempt + 1} failed: {final_error}")
                
                # Check for rate limit error (HTTP 429) or other transient issues
                if "quota" in final_error.lower() or "429" in final_error:
                    delay = INITIAL_DELAY * (2 ** attempt)
                    
                    if attempt < MAX_RETRIES - 1:
                        status_placeholder.warning(f"Quota exceeded (429). Retrying in {delay:.1f} seconds (Attempt {attempt + 2}/{MAX_RETRIES}).")
                        time.sleep(delay)
                    else:
                        # Last attempt failed
                        status_placeholder.error("Max retries reached. Quota limit exceeded. Please wait a few minutes before trying again.")
                        break # Exit the loop if all retries are exhausted
                else:
                    # Non-transient error (e.g., API key invalid, critical internal error)
                    status_placeholder.error(f"A non-retryable error occurred: {final_error}")
                    break

        status_placeholder.empty() # Clear the status message

        # Process the result after the loop
        if response:
            st.markdown(response)
            # Append model response to session state chat history
            st.session_state.messages.append({"role": "model", "content": response})
        else:
            # Handle final failure if response is still None
            error_message = f"Failed to generate response after {MAX_RETRIES} attempts. Details: {final_error}"
            st.error(error_message)
            st.session_state.messages.append({"role": "model", "content": f"Sorry, I failed to generate a response. Error: {final_error}"})
    # --- End Retry Logic ---

# --- Main Streamlit App ---

def main():
    # 1. Setup metadata and custom CSS
    st.set_page_config(page_title='DocBot Chat', layout='wide', page_icon='✨')
    st.title('DOCBOT Conversational Chat 📄🤖')
    set_sidebar_style() # Apply custom styling
    
    # Store timestamp for unique file saving
    if "timestamp" not in st.session_state:
        st.session_state.timestamp = int(time.time())

    # Sidebar for API Key and File Upload/History Management
    with st.sidebar:
        st.title('Configuration & History ⚙️')
        
        # --- API Key Section ---
        st.markdown('### 🔑 Gemini API Key')
        current_api_key = st.text_input('Enter your key:', 
                                        type='password',
                                        value=st.session_state.gemini_api_key,
                                        key="api_input_key",
                                        label_visibility="collapsed")
        
        if current_api_key != st.session_state.gemini_api_key: # CORRECTED: Changed gemini_key to gemini_api_key
            st.session_state.gemini_api_key = current_api_key
            st.session_state.conversational_chain = None 

        # --- Document Processing Section ---
        st.markdown('### 📁 Document Upload')
        uploaded_file = st.file_uploader('Choose a document file (.txt, .pdf, .docx)', 
                                         type=['txt', 'pdf', 'docx'],
                                         key="file_uploader",
                                         label_visibility="collapsed") 

        # Process Button: Only visible if a key and file are present, and the RAG chain isn't built yet
        if uploaded_file and st.session_state.gemini_api_key and st.session_state.conversational_chain is None:
            if st.button('🚀 Process Document and Start Chat', key='process_button'):
                setup_rag_chain(uploaded_file, st.session_state.gemini_api_key)
        
        # --- History Management Section ---
        st.markdown('---')
        st.markdown('### 💾 Conversation History')

        # 1. Load History
        history_file = st.file_uploader('Load Previous Conversation (JSON)', 
                                        type=['json'],
                                        key="history_loader")
        if history_file:
            load_chat_history(history_file)

        # 2. Save History
        if st.session_state.messages:
            if st.button('📥 Save Current Conversation', key='save_button'):
                save_chat_history(st.session_state.messages)

        # 3. Clear Session
        if st.session_state.conversational_chain is not None or st.session_state.messages:
             if st.button('🗑️ Clear All and Start New', key='clear_chat_button'):
                st.session_state.conversational_chain = None
                st.session_state.messages = []
                st.session_state.timestamp = int(time.time()) # Reset timestamp for new save file
                st.experimental_rerun()


    # --- Chat Interface ---

    # 1. Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # 2. Handle user input
    if st.session_state.conversational_chain:
        # Chat input is only available if the chain is set up
        prompt = st.chat_input("Ask a follow-up question about the document...")
        if prompt:
            handle_user_query(prompt)
    else:
        # Display instructions if the chain is not set up
        st.markdown(
            """
            👋 **Welcome to DocBot!**
            
            This is your conversational RAG (Retrieval-Augmented Generation) assistant.
            
            1. Enter your **Gemini API Key** in the sidebar.
            2. Upload a **PDF, DOCX, or TXT** file.
            3. Click **'🚀 Process Document and Start Chat'** to begin your conversation!
            
            ---
            
            ### History Tip:
            If you load a previous conversation using the sidebar, remember to **re-upload and re-process the original document** to enable the chatbot to answer questions about it again!
            """
        )

if __name__ == "__main__":
    main()
