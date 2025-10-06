import os
from langchain.chains.question_answering import load_qa_chain
from langchain.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# --- Configuration & Helpers ---
from config import GOOGLE_API_KEY

def get_vector_store(file_path):
    """
    Loads, splits, and embeds a PDF document into a FAISS vector store.
    """
    # 1. Load the PDF
    loader = PyPDFLoader(file_path)
    data = loader.load()

    # 2. Split the document into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(data)

    # 3. Create embeddings with Gemini and store them in FAISS
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=GOOGLE_API_KEY)
    vector_store = FAISS.from_documents(docs, embeddings)

    return vector_store

def get_rag_chain(vector_store):
    """
    Creates a RAG chain with a Gemini LLM.
    """
    # 1. Initialize the Gemini LLM
    llm = ChatGoogleGenerativeAI(model="gemini-pro", google_api_key=GOOGLE_API_KEY)
    
    # 2. Create the RAG chain
    # The 'stuff' chain type takes all retrieved documents and "stuffs" them into the prompt.
    chain = load_qa_chain(llm, chain_type="stuff")
    
    return lambda query: chain.run(input_documents=vector_store.similarity_search(query), question=query)