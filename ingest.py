import os
import shutil
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
# --- CORRECTED IMPORT ---
# This class was moved to its own library
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- CORRECTED PATHS ---
# Point directly to the MCA data and vectorstore paths
DATA_PATH = "data/mca/"
DB_FAISS_PATH = "vectorstore/db_mca/" # This now matches main.py

def create_vector_db():
    """
    Creates a single FAISS vector store for the MCA department.
    """
    if not os.path.exists(DATA_PATH):
        print(f"Data directory not found at '{DATA_PATH}'. Please create it and add your documents.")
        return

    print("Processing documents for the MCA department...")

    if os.path.exists(DB_FAISS_PATH):
        shutil.rmtree(DB_FAISS_PATH)
        print(f"Removed old vector store at {DB_FAISS_PATH}.")

    embeddings = HuggingFaceEmbeddings(
        model_name='sentence-transformers/all-MiniLM-L6-v2',
        model_kwargs={'device': 'cpu'}
    )

    loader = DirectoryLoader(DATA_PATH, glob='*.txt', loader_cls=TextLoader)
    documents = loader.load()

    if not documents:
        print(f"No documents found in '{DATA_PATH}'. Skipping.")
        return
        
    print(f"Processing {len(documents)} document(s) for the MCA department...")

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    texts = text_splitter.split_documents(documents)
    
    db = FAISS.from_documents(texts, embeddings)
    db.save_local(DB_FAISS_PATH)
    print(f"Vector store for MCA created and saved to {DB_FAISS_PATH}")

if __name__ == '__main__':
    create_vector_db()

