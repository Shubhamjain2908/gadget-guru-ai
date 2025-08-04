import os
import dotenv
import re
from typing import List

import chromadb
import vertexai
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google.auth import default
from langchain_google_vertexai import VertexAIEmbeddings
from vertexai.generative_models import GenerativeModel, Part

# --- CONFIGURATION ---
# Load environment variables from .env file
dotenv.load_dotenv()

# Constants from environment or defaults
GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID")
GCP_LOCATION = "us-central1"
CHROMA_HOST = "localhost"
CHROMA_PORT = "8000"
COLLECTION_NAME = "gadget_guru_v1"
EMBEDDING_MODEL_NAME = "text-embedding-004"
GENERATIVE_MODEL_NAME = "gemini-1.5-flash"
# --- INITIALIZATION ---

# Initialize FastAPI app
app = FastAPI(
    title="Gadget Guru AI",
    description="An advanced RAG-powered chatbot for electronics.",
    version="1.0.0",
)

# Initialize Vertex AI
print("🚀 Initializing Vertex AI...")
try:
    credentials, project = default()
    vertexai.init(project=GCP_PROJECT_ID, location=GCP_LOCATION, credentials=credentials)
    print("✅ Vertex AI initialized successfully.")
except Exception as e:
    print(f"❌ ERROR: Could not initialize Vertex AI. {e}")
    # In a real app, you might exit or handle this more gracefully
    raise

# Initialize ChromaDB Client
print("🚀 Initializing ChromaDB Client...")
try:
    chroma_client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    collection = chroma_client.get_collection(name=COLLECTION_NAME)
    print("✅ ChromaDB client initialized and collection loaded.")
except Exception as e:
    print(f"❌ ERROR: Could not initialize ChromaDB. Is it running? {e}")
    raise

# Initialize LangChain and Vertex AI Models
print("🚀 Initializing AI Models...")
try:
    embedding_model = VertexAIEmbeddings(model_name=EMBEDDING_MODEL_NAME, project=GCP_PROJECT_ID, credentials=credentials)
    generative_model = GenerativeModel(GENERATIVE_MODEL_NAME)
    print("✅ AI Models initialized.")
except Exception as e:
    print(f"❌ ERROR: Could not initialize AI models. {e}")
    raise

# --- API MODELS ---

class ChatRequest(BaseModel):
    """Request model for the /chat endpoint."""
    query: str
    top_k: int = 5 # Number of documents to retrieve

class ChatResponse(BaseModel):
    """Response model for the /chat endpoint."""
    answer: str
    context: list[str]

# --- ADVANCED RAG FUNCTIONS ---

def generate_query_variations(original_query: str, model: GenerativeModel) -> List[str]:
    """
    Uses an LLM to generate multiple variations of the user's query.
    """
    prompt = f"""
    You are an AI assistant specializing in query optimization for vector databases.
    Your task is to generate 3 different versions of a user's question to improve the recall of a semantic search system.
    The goal is to rephrase the query to capture different aspects or phrasings of the user's intent.
    Provide only a list of the generated questions, separated by newlines. Do not include a preamble or numbering.

    Original Question: {original_query}
    """
    try:
        response = model.generate_content([Part.from_text(prompt)])
        # Clean up the response: split by newline and strip whitespace/empty lines
        variations = [line.strip() for line in response.text.split('\n') if line.strip()]
        # Add the original query to the list as well
        variations.insert(0, original_query)
        return list(set(variations)) # Use set to ensure uniqueness
    except Exception as e:
        print(f"⚠️ Warning: Could not generate query variations. Using original query only. Error: {e}")
        return [original_query]

# --- API ENDPOINTS ---

@app.post("/chat", response_model=ChatResponse)
async def chat_handler(request: ChatRequest):
    """
    Handles the main chat interaction.
    Performs a naive RAG lookup and generates a response.
    """
    print(f"\nReceived query: '{request.query}'")

    try:
        # 1. Generate multiple query variations
        print("1. Generating query variations...")
        queries = generate_query_variations(request.query, generative_model)
        print(f"   Generated {len(queries)} queries: {queries}")

        # 2. Embed all query variations
        print(f"2. Embedding queries with {EMBEDDING_MODEL_NAME}...")
        query_embeddings = embedding_model.embed_documents(queries)
        print(f"   Generated {len(query_embeddings)} embeddings.")

        # 3. Query ChromaDB for relevant documents
        print(f"3. Querying ChromaDB for {request.top_k} relevant documents...")
        all_retrieved_docs = {} # Use a dict to de-duplicate documents by their content
        for i, embedding in enumerate(query_embeddings):
            results = collection.query(
                query_embeddings=[embedding],
                n_results=request.top_k
            )
            print(f"   Results for query '{queries[i]}': {len(results['documents'][0])} docs")
            for doc_content in results['documents'][0]:
                if doc_content not in all_retrieved_docs:
                    all_retrieved_docs[doc_content] = True
        
        unique_docs = list(all_retrieved_docs.keys())
        print(f"   Found {len(unique_docs)} unique documents after fusion.")

        # 4. Construct the prompt for the generative model
        context_str = "\n---\n".join(unique_docs)
        prompt = f"""
        You are the "Gadget Guru", a helpful AI assistant for an electronics store.
        Your knowledge is based on the provided context.
        Answer the user's question based *only* on the context below.
        If the context does not contain the answer, say "I'm sorry, but I don't have information on that based on the provided documents."

        CONTEXT:
        {context_str}

        USER'S QUESTION:
        {request.query}

        ANSWER:
        """
        
        # 5. Generate the final answer using Gemini
        print("5. Generating final answer with Gemini...")
        response = generative_model.generate_content([Part.from_text(prompt)])

        final_answer = response.text
        print(f"   Generated Answer: {final_answer[:100]}...")

        return ChatResponse(answer=final_answer, context=unique_docs)

    except Exception as e:
        print(f"❌ An error occurred: {e}")
        raise HTTPException(status_code=500, detail="An internal error occurred.")

@app.get("/")
def read_root():
    return {"message": "Welcome to the Gadget Guru AI API. Go to /docs to see the API documentation."}

