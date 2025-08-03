### **The Capstone Project: Chef's Tasting Menu**

Our goal is to build a fully functional, advanced RAG application that showcases the techniques we've learned. It needs to be robust, scalable, and something you'd be proud to show in a portfolio.

### **The Big Decision: Java (Spring Boot) vs. Python**

For the primary goal of this course—which is to **master advanced RAG techniques**—I strongly recommend we use **Python**.

**Why?** The Python ecosystem allows us to focus purely on the *AI logic* without getting sidetracked by potential integration challenges. We can implement every single technique we've discussed (Multi-Query, HyDE, Reranking, etc.) using mature, well-documented libraries. This will give you the smoothest and most comprehensive learning experience for the *RAG concepts themselves*.

Building this in Java is an excellent real-world challenge, but it's more a lesson in *systems integration* than in RAG. For our students' confidence, seeing these advanced techniques work flawlessly in Python will be more impactful.

### **The Project: "The Gadget Guru" AI Concierge**

Let's build a chatbot for a fictional high-end electronics store. It needs to be a true "guru" that can help customers with complex buying decisions.

* **Data Sources:** We'll scrape and use real-world data:
    * Product manuals for drones, cameras, and smartwatches (PDFs).
    * User reviews from a tech website (HTML).
    * Product specification sheets (CSVs or JSON).
* **The Challenge:** The data is messy and spread across different formats. A Naive RAG bot would fail spectacularly. Ours will excel.

### **The Architecture (Production-Ready)**

Here's our kitchen layout, incorporating your requirements:

1.  **The Frontend (Simple Web UI):** A clean HTML/CSS/JavaScript chat interface. No complex frameworks needed. It will communicate with our backend API.
2.  **The Backend API (The Chef):** A **Python FastAPI** application. It will expose a `/chat` endpoint that orchestrates the entire RAG pipeline. This will be our main focus.
3.  **The Vector Database (The Pantry):** We'll use a popular open-source vector store like **ChromaDB** or **FAISS**. We will run this using **Docker**, so setup is just one command: `docker-compose up`. This is exactly how it's done in production.
4.  **The LLM (The Oven):** As requested, we will use **Google's Gemini model via Vertex AI**. We'll connect to it using the official Google AI Python SDK.

**Workflow Diagram:**
`[User on Web] --> [FastAPI Backend (Python)] --> [Vector DB (Docker)] --> [Vertex AI (Gemini)]`

### **The Development Plan (Our Recipe)**

We will build this step-by-step, just like a real project.

* **Sprint 0: Setup & Configuration**
    * Set up Python environment.
    * Create a Google Cloud project and enable Vertex AI.
    * Set up a `docker-compose.yml` file for our vector database.
    * Implement best practices from the start: use `.env` files for configuration (like API keys) and set up structured logging.

* **Sprint 1: The Ingestion Pipeline (The Prep Station)**
    * Write a script (`ingest.py`) that reads our various data sources (PDFs, HTML, CSVs).
    * Clean the data (remove HTML tags, etc.).
    * Implement advanced chunking strategies (Module 3).
    * Generate embeddings using a Vertex AI embedding model.
    * Store the chunks and their embeddings in our Dockerized vector database.

* **Sprint 2: The Core API & Naive RAG**
    * Set up the FastAPI server.
    * Create the `/chat` endpoint.
    * Build a simple, "Naive RAG" pipeline first. This will be our baseline to prove how much better our advanced techniques are.

* **Sprint 3: Implementing the Advanced RAG Pipeline (The Fun Part!)**
    * We will iteratively upgrade our API by adding the techniques from our course:
        1.  **Query Transformation:** Implement Multi-Query and Step-Back Prompting (Module 4).
        2.  **Reranking:** Add a Cross-Encoder reranker for precision (Module 5).
        3.  **Routing:** Implement semantic routing to handle different types of questions (e.g., product comparison vs. simple FAQ).

* **Sprint 4: Dockerize & Deploy**
    * Write a `Dockerfile` for our FastAPI application.
    * Update our `docker-compose.yml` to run both our API and the vector database together.
    * Build the simple HTML/JS frontend to interact with our fully containerized, production-ready application.

This plan gives us a robust, impressive, and highly educational project. It directly applies every concept we've discussed in a real-world context.