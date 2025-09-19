import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- IMPORTANT: PASTE YOUR GROQ API KEY HERE ---
os.environ["GROQ_API_KEY"] = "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"

# Initialize FastAPI app and CORS
app = FastAPI()
origins = ["http://localhost", "http://localhost:3000"]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# --- Global variables ---
DB_FAISS_PATH = "vectorstore/db_mca/"
retriever = None
llm = None

# Pydantic model for the request body
class QuestionRequest(BaseModel):
    question: str

@app.on_event("startup")
async def startup_event():
    """
    Load all necessary models and data on server startup.
    """
    global retriever, llm
    
    # Load the vector store and create the retriever
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    db = FAISS.load_local(
        DB_FAISS_PATH, 
        embeddings, 
        allow_dangerous_deserialization=True
    )
    retriever = db.as_retriever(search_kwargs={'k': 3}) # Increased to 3 for better context

    # Initialize the Groq LLM
    llm = ChatGroq(
        model_name="llama-3.1-8b-instant",
        temperature=0.7
    )

@app.post("/api/ask")
async def ask_question(request: QuestionRequest):
    """
    API endpoint to receive a question and return a RAG-based answer.
    """
    if not retriever or not llm:
        return {"error": "Components not initialized"}, 503

    # Define the RAG chain using LangChain Expression Language (LCEL)
    prompt_template = """Use the following pieces of context to answer the user's question.
    If you don't know the answer, just say that you don't know. Be concise.

    Context: {context}
    Question: {question}

    Helpful answer:
    """
    prompt = ChatPromptTemplate.from_template(prompt_template)

    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    # Get the user's question from the request
    query = request.question
    
    # Invoke the chain to get an answer
    answer = rag_chain.invoke(query)
    return {"answer": answer}

@app.get("/")
def read_root():
    return {"message": "University Chatbot API is running!"}

