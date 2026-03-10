# 📚 PDF Study Assistant

An AI-powered study assistant that lets you upload a PDF and ask questions about its content. The system extracts text, builds a semantic search index, and generates answers using only the information from your document.

---

## Features

- **PDF Upload** – Upload any text-based PDF from the sidebar.
- **Automatic Text Extraction** – Uses PyPDF to extract text page-by-page.
- **Chunked Indexing** – Splits text with LangChain's `CharacterTextSplitter` for effective retrieval.
- **Semantic Search** – Embeds chunks with `sentence-transformers` and stores them in a FAISS vector database.
- **AI-Powered Answers** – Retrieves the most relevant chunks and generates answers with `google/flan-t5-base`.
- **PDF-Only Answers** – The model is instructed to answer strictly from the uploaded content.
- **Embedding Caching** – Re-uploading the same PDF skips reprocessing.
- **Chat History** – Conversation is maintained via Streamlit session state.
- **Custom Chat UI** – A polished HTML/CSS/JS chat-bubble interface embedded inside the app.

---

## Project Structure

```
pdf-study-bot/
├── app.py               # Streamlit backend – PDF processing, FAISS, LLM
├── requirements.txt     # Python dependencies
├── README.md            # This file
├── static/
│   ├── style.css        # Chat UI styles (bubbles, layout, animations)
│   └── script.js        # Dynamic chat rendering & scrolling logic
└── templates/
    └── index.html       # HTML template for the custom chat component
```

---

## Tech Stack

| Layer      | Technology                              |
|------------|-----------------------------------------|
| Backend    | Python, Streamlit                       |
| PDF Parsing| PyPDF                                   |
| Text Split | LangChain `CharacterTextSplitter`       |
| Embeddings | `sentence-transformers` (all-MiniLM-L6-v2) |
| Vector DB  | FAISS (faiss-cpu)                       |
| LLM        | HuggingFace `google/flan-t5-base`       |
| Frontend   | HTML, CSS, JavaScript                   |

---

## Setup & Installation

### 1. Clone the repository

```bash
git clone <repo-url>
cd pdf-study-bot
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** The first run will download the embedding model (~80 MB) and the flan-t5-base model (~990 MB). Ensure you have a stable internet connection.

### 4. Run the application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

## Project Execution Manual

This manual provides detailed, step-by-step instructions on how to successfully execute the application on your local machine.

### Prerequisites
- Windows OS (or macOS/Linux)
- Python 3.8+ installed
- Git installed (optional, for cloning)

### Step 1: Environment Setup
1. Open your terminal (PowerShell or Command Prompt on Windows).
2. Navigate to the project directory:
   ```bash
   cd path/to/pdf-study-bot
   ```
3. Create a Python virtual environment to isolate dependencies:
   ```bash
   python -m venv .venv
   ```
4. Activate the virtual environment:
   ```bash
   # On Windows PowerShell
   .\.venv\Scripts\Activate.ps1
   # OR on Windows CMD
   .venv\Scripts\activate.bat
   ```

### Step 2: Install Dependencies
With the virtual environment active, install all required packages from `requirements.txt`:
```bash
pip install -r requirements.txt
```
*(Note: If you encounter an error related to `langchain`, ensure you install `langchain-text-splitters` as well: `pip install langchain-text-splitters`)*

### Step 3: Start the Server
Run the Streamlit application using the following command:
```bash
streamlit run app.py
```
This will start the local server and automatically open the application in your default web browser at `http://localhost:8501`.

### Step 4: Interact with the Assistant
Once the page loads:
1. Locate the **Upload PDF** section on the left sidebar.
2. Click **Browse files** and select the PDF document you wish to study.
3. Wait for a success message indicating the PDF has been processed.
4. Use the chat input box at the bottom of the main screen to type questions about the PDF.
5. Retrieve answers generated purely from the context of your uploaded document!

---

## Usage

1. **Upload a PDF** – Click the file uploader in the left sidebar and select a PDF.
2. **Wait for processing** – The app extracts text, generates embeddings, and builds the FAISS index.
3. **Ask questions** – Type a question in the chat input at the bottom of the page.
4. **Read the answer** – The assistant responds using only information from the uploaded PDF.
5. **Custom Chat View** – Expand the "Custom Chat View" section to see the conversation in a polished HTML/CSS/JS bubble interface.

---

## Configuration

Key constants in `app.py` you can tune:

| Constant          | Default                | Description                        |
|-------------------|------------------------|------------------------------------|
| `CHUNK_SIZE`      | 1000                   | Characters per text chunk          |
| `CHUNK_OVERLAP`   | 200                    | Overlap between consecutive chunks |
| `TOP_K`           | 4                      | Chunks retrieved per query         |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2`    | Sentence-transformer model name    |
| `GENERATION_MODEL`| `google/flan-t5-base`  | HuggingFace model for answers      |
| `MAX_NEW_TOKENS`  | 512                    | Max tokens in generated answer     |

---

## How It Works

```
PDF Upload
    │
    ▼
Text Extraction (PyPDF)
    │
    ▼
Text Splitting (LangChain CharacterTextSplitter)
    │
    ▼
Embedding Generation (sentence-transformers)
    │
    ▼
FAISS Index (vector storage)
    │
    ▼
User Question → Embed → FAISS Search → Top-K Chunks
    │
    ▼
Prompt Construction (context + question)
    │
    ▼
Answer Generation (flan-t5-base) → Response
```

---

## Troubleshooting

- **"Could not extract text"** – The PDF may be image-based (scanned). This tool only supports text-based PDFs.
- **Slow first run** – Model downloads happen on first launch. Subsequent runs use cached models.
- **Out of memory** – For very large PDFs, reduce `CHUNK_SIZE` or use a machine with more RAM.

---
