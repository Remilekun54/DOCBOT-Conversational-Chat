import os
import logging
from docx import Document
import PyPDF2

# --- OPENAI TO GEMINI CHANGE 1: Update LangChain Imports ---
from langchain.text_splitter import CharacterTextSplitter
# Use the Google Generative AI components for Embeddings and LLM
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI 
from langchain_community.vectorstores import Chroma 
# --- NEW IMPORTS FOR CONVERSATIONAL CHAT ---
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate

# configure logging
logging.basicConfig(level=logging.INFO)

# Define the Prompt Template for the Conversational Chain
# This tells the LLM how to rephrase follow-up questions to include context from the history.
CONDENSE_PROMPT = """Given the following conversation and a follow-up question, rephrase the follow-up question to be a standalone question.
If the follow-up question is already a standalone question, use it as is.
Chat History:
{chat_history}
Follow Up Question: {question}
Standalone question:"""

class DocumentProcessor:

    """
    A class for processing documents and generating conversational responses using Gemini.

    Attributes:
        gemini_api_key (str): The API key for Gemini.

    Methods:
        __init__(self, gemini_api_key: str)
        get_text(self, uploaded_file: File) -> str
        _extract_text(self, uploaded_file: File, file_extension: str) -> str
        _get_pdf_text(self, pdf_file) -> str
        _get_docx_text(self, docx_file) -> str
        setup_conversational_chain(self, uploaded_file) -> ConversationalRetrievalChain
        generate_response(self, chain, query_text) -> str
    """

    def __init__(self, gemini_api_key):
        # Set the environment variable for LangChain/Google SDK to use
        os.environ["GOOGLE_API_KEY"] = gemini_api_key 
        self.gemini_api_key = gemini_api_key
    
    def get_text(self, uploaded_file):
        if not uploaded_file:
            logging.error('No file provided.')
            raise ValueError('File is empty or not provided!')

        file_extension = os.path.splitext(uploaded_file.name)[1].lower()
        
        # Added .txt support for robustness and consistency
        if file_extension in ['.pdf', '.docx', '.txt']:
            if file_extension == '.txt':
                # For .txt files, read the content directly
                uploaded_file.seek(0) # Ensure file pointer is at the beginning
                # Use .read().decode('utf-8') for Streamlit's UploadedFile object
                return uploaded_file.read().decode('utf-8')
            return self._extract_text(uploaded_file, file_extension)
        else:
            logging.error(f'Unsupported file type: {file_extension}')
            raise ValueError('Unsupported File Type!')

    def _extract_text(self, uploaded_file, file_extension):
        try:
            if file_extension == '.pdf':
                uploaded_file.seek(0)
                return self._get_pdf_text(uploaded_file)
            elif file_extension == '.docx':
                uploaded_file.seek(0)
                return self._get_docx_text(uploaded_file)
        except Exception as e:
            logging.exception(f'Error processing file: {e}')
            raise

    def _get_pdf_text(self, pdf_file):
        reader = PyPDF2.PdfReader(pdf_file)
        text = ''.join([page.extract_text() or '' for page in reader.pages])
        return text

    def _get_docx_text(self, docx_file):
        # Streamlit UploadedFile object can be passed directly to Document constructor
        doc = Document(docx_file)
        return ' '.join(paragraph.text for paragraph in doc.paragraphs)

    def setup_conversational_chain(self, uploaded_file):
        """Processes the document once and sets up the RAG chain for conversation."""
        
        document_text = self.get_text(uploaded_file)
        if not document_text:
            raise ValueError("Failed to extract text from document.")
            
        # 1. Split Text
        # Changed chunk_overlap to 200 for better context retention between chunks
        text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        texts = text_splitter.create_documents([document_text])
        
        # 2. Embeddings and Vector Store (Chroma)
        embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004") 
        db = Chroma.from_documents(texts, embeddings)
        retriever = db.as_retriever()
        
        # 3. LLM Setup
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)
        
        # 4. Memory Setup: ConversationBufferMemory is used by the chain to store history
        memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

        # 5. Create Conversational Chain
        chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=retriever,
            memory=memory,
            condense_question_prompt=PromptTemplate.from_template(CONDENSE_PROMPT),
            return_source_documents=False 
        )
        
        return chain

    def generate_response(self, chain, query_text):
        """Runs the query through the existing conversational RAG chain."""
        
        # The chain handles combining the chat history from its internal memory with the new query
        # We use .invoke with the specific input key 'question'
        result = chain.invoke({"question": query_text})
        
        return result['answer']