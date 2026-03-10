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

## Prerequisites

- **Python 3.10 or 3.11** (3.11 recommended). Download from [python.org](https://www.python.org/downloads/).
- **pip** (comes bundled with Python).
- **Git** (optional, for cloning the repository).
- A stable internet connection for the first run (model downloads).

---

## Setup & Installation

### 1. Clone the repository

```bash
git clone <repo-url>
cd pdf-study-bot
```

Or download and extract the ZIP, then open a terminal inside the `pdf-study-bot` folder.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

> If you get an "execution policy" error, run this first:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
> ```

**Windows (Command Prompt):**

```cmd
.venv\Scripts\activate.bat
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

After activation you should see `(.venv)` at the beginning of your terminal prompt.

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** The first run will also download the embedding model (~80 MB) and the flan-t5-base model (~990 MB). Ensure you have a stable internet connection.

### 5. Run the application

```bash
streamlit run app.py
```

Streamlit will start a local server and print a URL — by default:

```
Local URL:   http://localhost:8501
Network URL: http://<your-ip>:8501
```

Open **http://localhost:8501** in your browser to use the app.

### 6. Stop the application

Press `Ctrl + C` in the terminal where Streamlit is running.

---

## Step-by-Step Execution Manual

Below is a complete walkthrough to go from a fresh clone to a working app.

```
# 1. Open a terminal and navigate to the project folder
cd pdf-study-bot

# 2. Create & activate a virtual environment (Windows PowerShell example)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install all required packages
pip install -r requirements.txt

# 4. Launch the Streamlit app
streamlit run app.py
```

Once the app is running:

1. **Upload a PDF** — Click the file uploader in the left sidebar and select a text-based PDF.
2. **Wait for processing** — The app extracts text, splits it into chunks, generates embeddings, and builds the FAISS index. A success message with the chunk count appears when done.
3. **Ask questions** — Type a question in the chat input at the bottom of the page and press Enter.
4. **Read the answer** — The assistant responds using only information from the uploaded PDF.
5. **Custom Chat View** — Expand the "Custom Chat View" section below the chat to see the conversation in a polished HTML/CSS/JS bubble interface.
6. **Upload a new PDF** — Simply upload another file from the sidebar; the chat history resets automatically.

---

## Common Commands Reference

| Task | Command |
|------|---------|
| Create virtual environment | `python -m venv .venv` |
| Activate venv (PowerShell) | `.\.venv\Scripts\Activate.ps1` |
| Activate venv (cmd) | `.venv\Scripts\activate.bat` |
| Activate venv (bash) | `source .venv/bin/activate` |
| Install dependencies | `pip install -r requirements.txt` |
| Run the app | `streamlit run app.py` |
| Stop the app | `Ctrl + C` |
| Deactivate venv | `deactivate` |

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

## License

MIT
