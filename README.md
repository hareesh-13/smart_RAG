# 📚 # RAGFusion AI |
###  Multimodal RAG, Hybrid Retrieval & Answer Verification

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Flask-Backend-black?logo=flask" alt="Flask">
  <img src="https://img.shields.io/badge/Google-Gemini%20AI-blue?logo=googlegemini" alt="Gemini">
  <img src="https://img.shields.io/badge/AI-RAG-purple" alt="RAG">
  <img src="https://img.shields.io/badge/Search-Hybrid-orange" alt="Hybrid Search">
  <img src="https://img.shields.io/badge/Deployment-Render-green?logo=render" alt="Render">
</p>

An intelligent multimodal **Retrieval-Augmented Generation (RAG)** application that transforms PDFs and images into searchable knowledge, generates context-aware answers with citations, and verifies information against document evidence and online sources.

---

## 📌 Overview

Traditional document chatbots can struggle with complex layouts, tables, diagrams, and unsupported AI-generated answers.

**DocuVerity AI** addresses these challenges through multimodal document ingestion, hybrid information retrieval, LLM-based relevance grading, and evidence-backed answer generation.

The application combines semantic search, keyword retrieval, Gemini Vision, and Google Search grounding in a unified Flask-based workspace.

## ✨ Key Features

### 📄 Multimodal Document Processing

- Upload PDF, PNG, JPEG, and WebP files.
- Extract textual content and structured tables.
- Analyze diagrams, charts, and images using Gemini Vision.
- Process mathematical equations with LaTeX rendering.
- Query multiple uploaded documents.

### 🔍 Hybrid Retrieval-Augmented Generation

- Generate 768-dimensional embeddings using `gemini-embedding-001`.
- Combine dense vector similarity with BM25 lexical retrieval.
- Apply Reciprocal Rank Fusion (RRF) to combine retrieval rankings.
- Filter retrieval by text, tables, or figures.
- Support document-specific and multi-document queries.

### 🎯 Evidence-Based Answer Generation

- Generate context-aware answers using Google Gemini.
- Provide filename and page-level citations.
- Grade retrieved passages for relevance.
- Rewrite unsuccessful retrieval queries automatically.
- Verify generated claims against retrieved evidence.

### 🌐 Real-Time Web Grounding

- Search online when requested information is missing.
- Cross-check document answers against grounded web sources.
- Provide source links for externally retrieved information.
- Support manual term and sentence lookup.
- Include fallback search handling.

### 💻 Intelligent Document Workspace

- Document upload and deletion.
- Configurable answer depth.
- Interactive question-answer history.
- Answer caching and document versioning.
- PDF page previews and mathematical equation rendering.
- Flask REST API and health endpoint.

---

## 🏗️ System Architecture

```text
          PDF / Image Documents
                   |
                   v
       Multimodal Document Parser
       PyMuPDF | PDFPlumber | Vision
                   |
                   v
       Document Chunking & Metadata
                   |
                   v
          Gemini Vector Embeddings
                   |
                   v
              User Query
                   |
                   v
        +------------------------+
        |    Hybrid Retrieval    |
        |                        |
        | BM25 + Dense Search    |
        | Reciprocal Rank Fusion |
        +------------------------+
                   |
                   v
          LLM Relevance Grading
                   |
                   v
        Evidence-Based Generation
                   |
                   v
          Citation & Verification
                   |
                   v
      Optional Google Search Grounding
                   |
                   v
             Final Response
```

## 🛠️ Tech Stack

| Category | Technology |
|---|---|
| Programming | Python |
| Backend | Flask, Gunicorn |
| Generative AI | Google Gemini |
| Embeddings | Gemini Embedding |
| Retrieval | BM25, NumPy, RRF |
| PDF Processing | PyMuPDF, PDFPlumber |
| Image Processing | Pillow, Gemini Vision |
| Validation | Pydantic |
| Frontend | HTML, CSS, JavaScript |
| Equation Rendering | KaTeX |
| Web Search | Google Search Grounding, DuckDuckGo fallback |
| Deployment | Render |

---

## ⚙️ How It Works

### 1. Document Ingestion

The application extracts content from uploaded documents, including text, tables, and optional visual information. Extracted content is divided into searchable passages with document and page metadata.

### 2. Embedding Generation

Document passages are converted into normalized 768-dimensional vectors using Google's Gemini embedding model.

### 3. Hybrid Retrieval

The application combines:

- **BM25:** Retrieves passages using lexical keyword relevance.
- **Dense Retrieval:** Retrieves passages using semantic vector similarity.
- **Reciprocal Rank Fusion:** Combines lexical and semantic rankings.

### 4. Relevance Grading

Gemini evaluates retrieved passages to determine whether they contain evidence relevant to the user's question. The system can rewrite the original query when initial retrieval is insufficient.

### 5. Answer Generation

Gemini generates an answer using relevant document evidence and includes citations identifying the supporting document and page.

### 6. Answer Verification

A secondary model assessment checks whether factual claims are supported by the cited evidence.

### 7. Optional Web Search

When requested, the application retrieves online information for missing answers or independently compares a document-based answer with web evidence.

---

## 📂 Project Structure

```text
smart_RAG/
|
|-- app.py             # Flask application and API
|-- rag_engine.py      # Retrieval, embeddings and AI pipeline
|-- parser.py          # Document and content extraction
|-- media_input.py     # Media upload handling
|-- answers.py         # Response structures
|-- templates/         # HTML templates
|-- static/            # Frontend assets
|-- test_app.py        # Application tests
|-- test_features.py   # Feature tests
|-- requirements.txt   # Python dependencies
|-- .env.example       # Environment configuration
|-- render.yaml        # Render deployment
|-- Procfile           # Process configuration
|-- .gitignore
`-- README.md
```

## 🚀 Installation and Setup

### Prerequisites

- Python
- Google Gemini API key
- pip package manager

### 1. Clone the Repository

```bash
git clone https://github.com/hareesh-13/smart_RAG.git
cd smart_RAG
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file using the example configuration.

**Windows PowerShell:**

```powershell
Copy-Item .env.example .env
```

**Linux / macOS:**

```bash
cp .env.example .env
```

Add your Gemini API key:

```env
GEMINI_API_KEY=your_api_key_here
```

Get your API key from [Google AI Studio](https://aistudio.google.com/).

Optional model configuration:

```env
GEMINI_MODEL=gemini-2.5-flash
GEMINI_SEARCH_FALLBACK_MODEL=gemini-2.5-flash-lite
```

> **Important:** Never commit your actual API key or `.env` file to GitHub.

### 5. Run the Application

```bash
python app.py
```

Open the application in your browser:

```text
http://127.0.0.1:5000
```

---

## 🎯 Example Use Cases

- Research paper analysis and summarization.
- Question answering across technical documentation.
- Financial report and table analysis.
- Academic notes and study material exploration.
- Diagram and image understanding.
- Knowledge retrieval across multiple documents.
- Verification of document-based factual claims.

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Application health and configuration |
| POST | `/ingest` | Upload and process a document |
| POST | `/query` | Query uploaded documents |
| DELETE | `/documents/<document_id>` | Delete a document |
| POST | `/api/lookup-term` | Look up a term or sentence online |

### Example Document Query

```json
{
  "question": "What are the key findings?",
  "block_type": "all",
  "detail": "detailed",
  "explain": true
}
```

## 🧪 Running Tests

```bash
python -m unittest -v
```

---

## ☁️ Deployment

The repository includes configuration for deployment on Render.

1. Push the repository to GitHub.
2. Create a Web Service on [Render](https://render.com/).
3. Connect the GitHub repository.
4. Configure `GEMINI_API_KEY` as an environment variable.
5. Deploy the application.

The current application uses in-memory document storage. Uploaded documents and indexes are cleared when the process restarts.

## ⚠️ Limitations

- The application is designed for single-user use with a shared in-memory index.
- Gemini API access and available quota are required.
- Large documents can increase processing time and API usage.
- Vision analysis may increase latency and cost.
- Mathematical transcription may require manual verification.
- LLM-based verification does not guarantee factual accuracy.
- Extracted document content and queries are sent to Gemini.
- Public multi-user deployment requires additional authentication, isolation, and security controls.

## 🔮 Future Enhancements

- [ ] Persistent vector database integration using FAISS or ChromaDB.
- [ ] Cross-encoder reranking.
- [ ] Streaming AI responses.
- [ ] RAGAS-based retrieval and generation evaluation.
- [ ] User authentication and document isolation.
- [ ] Docker containerization.
- [ ] Automated CI/CD with GitHub Actions.
- [ ] Performance benchmarking and latency optimization.

---

## 👨‍💻 Author

**Hareesh Kakedu**

GitHub: [@hareesh-13](https://github.com/hareesh-13)

Project Repository: [DocuVerity AI](https://github.com/hareesh-13/smart_RAG)

## 📜 License

No license has been specified in this repository.

---

<p align="center">
  If you find this project useful, consider giving it a ⭐!
</p>
