import os
import dotenv
import json
from typing import List

import chromadb
import vertexai
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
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
    version="2.0.0",
)

app.mount("/static", StaticFiles(directory="app/static"), name="static")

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
    top_k: int = 15 # Number of documents to retrieve

class ChatResponse(BaseModel):
    """Response model for the /chat endpoint."""
    answer: str
    context: list[str]

# --- ADVANCED RAG FUNCTIONS ---

def route_query(query: str, model: GenerativeModel) -> str:
    """
    Classifies the user's query to decide the handling path.
    """
    prompt = f"""
    You are an intelligent routing agent. Classify the user's query into one of the following categories:
    1. "product_inquiry": The user is asking a question about a product's features, specifications, usage, or troubleshooting.
    2. "general_conversation": The user is making a greeting, asking about you, or having a casual conversation.
    3. "unsupported_request": The user is asking a question that is off-topic, like about the weather, news, or other subjects not related to electronics.

    Return only the category name as a single string.

    User Query: "{query}"
    Category:
    """
    try:
        response = model.generate_content([Part.from_text(prompt)])
        route = response.text.strip()
        if route not in ["product_inquiry", "general_conversation", "unsupported_request"]:
            return "product_inquiry" # Default to product inquiry if classification fails
        return route
    except Exception as e:
        print(f"⚠️ Warning: Query routing failed. Defaulting to 'product_inquiry'. Error: {e}")
        return "product_inquiry"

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


def rerank_with_gemini(query: str, documents: List[str], model: GenerativeModel) -> List[str]:
    """
    Reranks a list of documents based on their relevance to a query using Gemini.
    """
    if not documents:
        return []
        
    # Create a numbered list of documents
    docs_with_indices = [f"Document {i}:\n{doc}" for i, doc in enumerate(documents)]
    docs_str = "\n\n---\n\n".join(docs_with_indices)

    prompt = f"""
    You are a helpful AI assistant acting as a relevance filter.
    I have a user's query and a list of retrieved documents. Your task is to identify the top 5 most relevant documents that directly help answer the user's query.

    USER'S QUERY:
    "{query}"

    RETRIEVED DOCUMENTS:
    {docs_str}

    Based on the query, which of these documents are the most relevant?
    Return a JSON object with a single key "relevant_indices" containing a list of the integer indices of the top 5 most relevant documents.
    Example:
    {{
      "relevant_indices": [0, 3, 5, 8, 12]
    }}
    """
    try:
        response = model.generate_content([Part.from_text(prompt)])
        # Extract the JSON part from the response
        json_str = response.text.strip().split('```json\n')[-1].split('```')[0]
        result = json.loads(json_str)
        relevant_indices = result.get("relevant_indices", [])
        
        # Return the actual documents based on the identified indices
        reranked_docs = [documents[i] for i in relevant_indices if i < len(documents)]
        return reranked_docs
    except (json.JSONDecodeError, KeyError, Exception) as e:
        print(f"⚠️ Warning: Could not parse reranking response. Returning original top 5 documents. Error: {e}")
        # Fallback to simple truncation if reranking fails
        return documents[:5]


# --- API ENDPOINTS ---

@app.post("/chat", response_model=ChatResponse)
async def chat_handler(request: ChatRequest):
    """
    Handles the main chat interaction.
    Performs a naive RAG lookup and generates a response.
    """
    print(f"\nReceived query: '{request.query}'")

    try:
        # 1. Route the query to determine handling path
        print("1. Routing query...")
        intent = route_query(request.query, generative_model)
        print(f"   Detected intent: {intent}")

        if intent == "general_conversation":
            print("   Handling as general conversation...")
            response = generative_model.generate_content(f"You are a helpful and friendly AI assistant. Respond to the user's message: {request.query}")
            return ChatResponse(answer=response.text, context=[])

        if intent == "unsupported_request":
            print("   Handling as unsupported request...")
            answer = "I'm sorry, but I'm the Gadget Guru, specialized in electronics. I can't help with topics like weather or news. How can I assist you with a product today?"
            return ChatResponse(answer=answer, context=[])

        # --- If intent is "product_inquiry", proceed with the full RAG pipeline ---
        print("   Handling as product inquiry. Starting RAG pipeline...")

        # 2. Generate multiple query variations
        print("2. Generating query variations...")
        queries = generate_query_variations(request.query, generative_model)
        print(f"   Generated {len(queries)} queries: {queries}")

        # 3. Embed all query variations
        print(f"3. Embedding queries with {EMBEDDING_MODEL_NAME}...")
        query_embeddings = embedding_model.embed_documents(queries)
        print(f"   Generated {len(query_embeddings)} embeddings.")

        # 4. Query ChromaDB for relevant documents
        print(f"4. Querying ChromaDB for {request.top_k} relevant documents...")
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

        # 5. Rerank the results for relevance
        print("5. Reranking retrieved documents with Gemini...")
        reranked_content = rerank_with_gemini(request.query, unique_docs, generative_model)
        print(f"   Reranked to top {len(reranked_content)} documents.")

        # 6. Construct the prompt for the generative model
        context_str = "\n---\n".join(reranked_content)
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
        
        # 7. Generate the final answer using Gemini
        print("7. Generating final answer with Gemini...")
        response = generative_model.generate_content([Part.from_text(prompt)])

        final_answer = response.text
        print(f"   Generated Answer: {final_answer[:100]}...")

        return ChatResponse(answer=final_answer, context=unique_docs)

    except Exception as e:
        print(f"❌ An error occurred: {e}")
        raise HTTPException(status_code=500, detail="An internal error occurred.")

@app.get("/")
async def read_root():
    return FileResponse('app/static/index.html')
