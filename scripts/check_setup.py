import os
import dotenv
import chromadb
import vertexai
from vertexai.generative_models import GenerativeModel
from google.auth import default

def main():
    """
    A script to verify that all our core components are set up correctly.
    """
    print("🚀 Starting setup verification...")

    # 1. Load Environment Variables
    print("\n[1/4] Loading environment variables...")
    dotenv.load_dotenv()
    credentials, project = default()
    print(f"✅ Credentials loaded: {credentials}")
    print(f"✅ Project loaded: {project}")
    project_id = os.getenv("GCP_PROJECT_ID")
    if not project_id:
        print("❌ ERROR: GCP_PROJECT_ID not found in .env file.")
        return
    print(f"✅ GCP Project ID loaded: {project_id}")

    # 2. Verify Vertex AI Connection
    print("\n[2/4] Verifying connection to Google Vertex AI...")
    try:
        vertexai.init(project=project_id, location="us-central1", credentials=credentials)
        model = GenerativeModel("gemini-1.5-flash")
        print("✅ Successfully initialized Vertex AI client.")
    except Exception as e:
        print(f"❌ ERROR: Could not connect to Vertex AI. Please check your GCP setup and authentication.")
        print(f"   Details: {e}")
        return

    # 3. Verify ChromaDB Connection
    print("\n[3/4] Verifying connection to ChromaDB...")
    try:
        # Using the default settings for a local Docker container
        chroma_client = chromadb.HttpClient(host='localhost', port=8000)
        # Heartbeat is a simple way to check if the server is alive
        heartbeat = chroma_client.heartbeat()
        print(f"✅ Successfully connected to ChromaDB. Server version: {heartbeat}")
    except Exception as e:
        print(f"❌ ERROR: Could not connect to ChromaDB. Is the Docker container running?")
        print(f"   Run 'docker-compose up -d' in your terminal.")
        print(f"   Details: {e}")
        return

    # 4. A small test with the LLM
    print("\n[4/4] Performing a quick test with the LLM...")
    try:
        response = model.generate_content("What is the main purpose of a RAG system?")
        print("✅ LLM Test successful!")
        print(f"   LLM Response: {response.text[:80]}...") # Print first 80 chars
    except Exception as e:
        print(f"❌ ERROR: LLM test failed.")
        print(f"   Details: {e}")
        return

    print("\n🎉 All checks passed! Your kitchen is set up and ready for Sprint 1.")

if __name__ == "__main__":
    main()
