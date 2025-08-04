import os
import dotenv
from glob import glob

import chromadb
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_vertexai import VertexAIEmbeddings
from google.auth import default

# --- CONFIGURATION ---
# Load environment variables from .env file
dotenv.load_dotenv()

# Constants
SOURCE_DIRECTORY = "data/pdfs"
CHROMA_HOST = "localhost"
CHROMA_PORT = "8000"
COLLECTION_NAME = "gadget_guru_v1"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

# Initialize Vertex AI
# Using google.auth.default() to automatically find credentials
credentials, project_id = default()

# --- HELPER FUNCTIONS ---

def load_documents(directory_path: str) -> list:
    """
    Loads all PDF documents from a specified directory.

    Args:
        directory_path: The path to the directory containing PDF files.

    Returns:
        A list of loaded document objects.
    """
    print(f"📚 Loading documents from: {directory_path}")
    # Using glob to find all files ending with .pdf
    pdf_files = glob(os.path.join(directory_path, "*.pdf"))
    
    if not pdf_files:
        print(f"⚠️ No PDF files found in '{directory_path}'.")
        return []

    loaders = [PyPDFLoader(file_path) for file_path in pdf_files]
    all_docs = []
    for loader in loaders:
        all_docs.extend(loader.load())
    
    print(f"✅ Loaded {len(all_docs)} pages from {len(pdf_files)} PDF files.")
    return all_docs

def split_documents(documents: list) -> list:
    """
    Splits the loaded documents into smaller chunks for processing.
    This is our "chopping" station.

    Args:
        documents: A list of loaded document objects.

    Returns:
        A list of document chunks.
    """
    print(f"🔪 Splitting {len(documents)} pages into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = text_splitter.split_documents(documents)
    print(f"✅ Split into {len(chunks)} chunks.")
    return chunks

def get_chroma_client():
    """
    Initializes and returns a ChromaDB client.
    """
    print("Connecting to ChromaDB...")
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    return client

def main():
    """
    Main function to run the ingestion pipeline.
    """
    print("🚀 Starting the Gadget Guru ingestion pipeline...")

    # 1. Load the raw documents from our data directory
    documents = load_documents(SOURCE_DIRECTORY)
    if not documents:
        print("Pipeline halted as no documents were loaded.")
        return

    # 2. Split the documents into manageable chunks
    chunks = split_documents(documents)

    # 3. Initialize the embedding model
    # This model will convert our text chunks into numerical vectors
    print("🧠 Initializing Vertex AI embedding model...")
    embedding_model = VertexAIEmbeddings(
        model_name="text-embedding-004",
        project=os.getenv("GCP_PROJECT_ID"),
        credentials=credentials
    )

    # 4. Connect to ChromaDB and create/get a collection
    chroma_client = get_chroma_client()
    print(f"🗂️ Getting or creating ChromaDB collection: '{COLLECTION_NAME}'")
    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"} # Using cosine distance for similarity
    )
    
    # 5. Embed and store the chunks in ChromaDB
    print(f"📦 Adding {len(chunks)} document chunks to the collection...")
    
    # ChromaDB requires IDs for each document. We'll generate simple ones.
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    
    # Extract the text content from each chunk
    chunk_texts = [chunk.page_content for chunk in chunks]

    # Add to collection in batches to avoid overwhelming the server
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch_ids = ids[i:i+batch_size]
        batch_texts = chunk_texts[i:i+batch_size]
        
        # The embedding process happens automatically here
        # Note: ChromaDB's add method can take documents directly
        # but we are showing the embedding step conceptually.
        # For LangChain integration, we'd typically use a VectorStore wrapper.
        # Here we do it more manually for clarity.
        
        batch_embeddings = embedding_model.embed_documents(batch_texts)
        
        collection.add(
            embeddings=batch_embeddings,
            documents=batch_texts,
            ids=batch_ids
        )
        print(f"   ...added batch {i//batch_size + 1}")

    print("\n🎉 Ingestion complete!")
    print(f"✅ Successfully added {collection.count()} documents to the '{COLLECTION_NAME}' collection.")


if __name__ == "__main__":
    main()
