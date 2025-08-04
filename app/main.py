import os
import dotenv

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
    top_k: int = 3 # Number of documents to retrieve

class ChatResponse(BaseModel):
    """Response model for the /chat endpoint."""
    answer: str
    context: list[str]

# --- API ENDPOINTS ---

@app.post("/chat", response_model=ChatResponse)
async def chat_handler(request: ChatRequest):
    """
    Handles the main chat interaction.
    Performs a naive RAG lookup and generates a response.
    """
    print(f"\nReceived query: '{request.query}'")

    try:
        # 1. Embed the user's query
        print(f"1. Embedding query with {EMBEDDING_MODEL_NAME}...")
        query_embedding = embedding_model.embed_query(request.query)

        # 2. Query ChromaDB for relevant documents
        print(f"2. Querying ChromaDB for {request.top_k} relevant documents...")
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=request.top_k
        )
        
        retrieved_docs = results['documents'][0]
        print(f"   Found {len(retrieved_docs)} documents.")

        # 3. Construct the prompt for the generative model
        context_str = "\n---\n".join(retrieved_docs)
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
        
        # 4. Generate the final answer using Gemini
        print("4. Generating final answer with Gemini...")
        response = generative_model.generate_content([Part.from_text(prompt)])

        final_answer = response.text
        print(f"   Generated Answer: {final_answer[:100]}...")

        return ChatResponse(answer=final_answer, context=retrieved_docs)

    except Exception as e:
        print(f"❌ An error occurred: {e}")
        raise HTTPException(status_code=500, detail="An internal error occurred.")

@app.get("/")
def read_root():
    return {"message": "Welcome to the Gadget Guru AI API. Go to /docs to see the API documentation."}

