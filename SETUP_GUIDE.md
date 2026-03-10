# PDF Study Assistant – Setup & Execution Guide

Follow these steps **in order** to set up and run the project.

---

## Step 1: Install Python

- Download **Python 3.11** from https://www.python.org/downloads/
- During installation, **check "Add Python to PATH"**
- Verify installation by opening a terminal and running:

```
python --version
```

You should see something like `Python 3.11.x`.

---

## Step 2: Open a Terminal in the Project Folder

- Open **PowerShell** (or Command Prompt) on Windows
- Navigate to the project directory:

```
cd "C:\path\to\pdf-study-bot"
```

Replace the path with the actual location of the project on your machine.

---

## Step 3: Create a Virtual Environment

Run the following command to create an isolated Python environment:

```
python -m venv .venv
```

This creates a `.venv` folder inside the project directory.

---

## Step 4: Activate the Virtual Environment

### Windows (PowerShell)

```
.\.venv\Scripts\Activate.ps1
```

> **If you get an execution policy error**, run this command first and then retry:
> ```
> Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
> ```

### Windows (Command Prompt)

```
.venv\Scripts\activate.bat
```

### macOS / Linux

```
source .venv/bin/activate
```

**How to confirm it worked:** You should see `(.venv)` at the beginning of your terminal prompt.

---

## Step 5: Install the Required Packages

```
pip install -r requirements.txt
```

This will download and install all necessary libraries (Streamlit, PyPDF, LangChain, FAISS, Transformers, etc.).

> **First-time note:** The installation may take several minutes depending on your internet speed. The AI models (~1 GB total) will be downloaded automatically when you first run the app.

---

## Step 6: Run the Application

```
streamlit run app.py
```

After a few seconds, you will see output like:

```
  You can now view your Streamlit app in your browser.

  Local URL:   http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

Open **http://localhost:8501** in your web browser.

---

## Step 7: Use the Application

1. In the browser, click the **file uploader** in the left sidebar.
2. Select a **text-based PDF** file from your computer.
3. Wait for the processing to complete (you will see a success message with the chunk count).
4. Type a question in the **chat input** at the bottom of the page and press **Enter**.
5. The assistant will answer using only information from the uploaded PDF.

---

## Step 8: Stop the Application

Go back to the terminal and press:

```
Ctrl + C
```

This stops the Streamlit server.

---

## Step 9: Deactivate the Virtual Environment (Optional)

When you are done, you can deactivate the virtual environment:

```
deactivate
```

---

## Running the Project Again (After Initial Setup)

Once the initial setup is complete, you only need **three commands** to run the project again:

```
cd "C:\path\to\pdf-study-bot"
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

---

## Quick Reference

| Step | Command |
|------|---------|
| Create virtual environment | `python -m venv .venv` |
| Activate (PowerShell) | `.\.venv\Scripts\Activate.ps1` |
| Activate (cmd) | `.venv\Scripts\activate.bat` |
| Activate (bash) | `source .venv/bin/activate` |
| Install packages | `pip install -r requirements.txt` |
| Run the app | `streamlit run app.py` |
| Stop the app | `Ctrl + C` |
| Deactivate venv | `deactivate` |

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `python` is not recognized | Reinstall Python and check "Add to PATH" |
| Execution policy error (PowerShell) | Run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` |
| `pip install` fails with network error | Check your internet connection and retry |
| "Could not extract text from PDF" | The PDF may be image-based (scanned). Only text-based PDFs are supported |
| App is slow on first run | Models are being downloaded (~1 GB). Subsequent runs will be faster |
| Out of memory error | Close other applications or try with a smaller PDF |

---

## How the Project Works (Behind the Scenes)

Understanding what happens internally helps you debug issues and customize the app.

### Architecture Overview

```
User uploads PDF
       |
       v
  +-----------------+
  | Text Extraction  |  PyPDF reads every page and extracts raw text
  +-----------------+
       |
       v
  +-----------------+
  | Text Splitting   |  LangChain splits text into overlapping chunks
  |                  |  (1000 chars each, 200 char overlap)
  +-----------------+
       |
       v
  +-----------------+
  | Embedding        |  sentence-transformers converts each chunk
  |                  |  into a 384-dimensional vector
  +-----------------+
       |
       v
  +-----------------+
  | FAISS Index      |  Vectors are stored in a FAISS index for
  |                  |  fast similarity search
  +-----------------+
       |
       v
  User asks a question
       |
       v
  +-----------------+
  | Query Embedding  |  The question is converted to a vector
  +-----------------+
       |
       v
  +-----------------+
  | Similarity Search|  FAISS finds the top 4 most relevant chunks
  +-----------------+
       |
       v
  +-----------------+
  | Answer Generation|  flan-t5-base reads the chunks + question
  |                  |  and generates a context-based answer
  +-----------------+
       |
       v
  Answer displayed in chat
```

### Key Components Explained

| Component | File | Purpose |
|-----------|------|---------|
| **Streamlit App** | `app.py` | Web framework that handles the UI, session state, sidebar, and chat interface |
| **PDF Reader** | `app.py` → `extract_text_from_pdf()` | Reads each page of the uploaded PDF and joins the text |
| **Text Splitter** | `app.py` → `split_text_into_chunks()` | Breaks large text into manageable overlapping chunks for better retrieval |
| **Embedding Model** | `app.py` → `load_embedding_model()` | Loads `all-MiniLM-L6-v2` to convert text into numerical vectors |
| **FAISS Index** | `app.py` → `build_faiss_index()` | Creates a vector database for fast cosine similarity search |
| **Retriever** | `app.py` → `retrieve_relevant_chunks()` | Finds the top-K chunks most similar to the user's question |
| **Answer Generator** | `app.py` → `generate_answer()` | Uses `google/flan-t5-base` to produce a natural language answer from context |
| **Custom Chat UI** | `templates/index.html`, `static/style.css`, `static/script.js` | A polished HTML/CSS/JS chat interface embedded inside Streamlit |
| **Caching** | `app.py` → `_file_hash()` | MD5 hash of the PDF ensures reprocessing is skipped for the same file |

### Configurable Parameters

You can adjust these constants at the top of `app.py` to fine-tune behaviour:

| Parameter | Default Value | What It Controls |
|-----------|---------------|------------------|
| `CHUNK_SIZE` | 1000 | Number of characters per text chunk. Larger = more context per chunk but fewer chunks |
| `CHUNK_OVERLAP` | 200 | Overlap between consecutive chunks. Prevents information loss at chunk boundaries |
| `TOP_K` | 4 | Number of relevant chunks retrieved per question. Higher = more context but slower |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | The sentence-transformer model used for embeddings. Lightweight and fast |
| `GENERATION_MODEL` | `google/flan-t5-base` | The language model used to generate answers. Free and runs locally |
| `MAX_NEW_TOKENS` | 512 | Maximum length of the generated answer in tokens |

### Project File Structure

```
pdf-study-bot/
├── .venv/                 # Virtual environment (created during setup, not in git)
├── app.py                 # Main application – all backend logic
├── requirements.txt       # Python package dependencies
├── README.md              # Project overview and documentation
├── SETUP_GUIDE.md         # This file – step-by-step execution guide
├── static/
│   ├── style.css          # CSS for chat bubble styling, layout, animations
│   └── script.js          # JavaScript for dynamic chat rendering & auto-scroll
└── templates/
    └── index.html         # HTML template for the custom chat component
```

### Dependencies (What Gets Installed)

| Package | Version | Role |
|---------|---------|------|
| `streamlit` | >= 1.30.0 | Web framework for the interactive UI |
| `pypdf` | >= 3.17.0 | Extracts text from PDF files |
| `langchain` | >= 0.1.0 | Core LangChain framework |
| `langchain-text-splitters` | >= 0.0.1 | Provides `CharacterTextSplitter` for chunking text |
| `langchain-community` | >= 0.0.10 | Community integrations for LangChain |
| `langchain-huggingface` | >= 0.0.1 | HuggingFace integrations for LangChain |
| `faiss-cpu` | >= 1.7.4 | Facebook's vector similarity search library (CPU version) |
| `sentence-transformers` | >= 2.2.2 | Converts text to embeddings using pre-trained models |
| `transformers` | >= 4.36.0 | HuggingFace library for loading and running language models |
| `torch` | >= 2.1.0 | PyTorch – deep learning backend required by transformers |

---

## Limitations & Notes

- **Text-based PDFs only** – Scanned/image-based PDFs will not work (no OCR is included).
- **Local models** – All AI models run locally on your machine. No API keys or cloud services are needed.
- **First run is slow** – Models (~1 GB) are downloaded and cached. Subsequent runs load instantly.
- **Answer quality** – `flan-t5-base` is a small model. For better answers, you can swap it with a larger model (e.g., `flan-t5-large`) by changing `GENERATION_MODEL` in `app.py`, but it will require more RAM.
- **No persistent storage** – Chat history and uploaded PDFs are stored in Streamlit session state only. Refreshing the browser page resets the session.
- **Single PDF at a time** – Uploading a new PDF replaces the previous one and resets the chat.

---

## Summary

Here is a quick recap of everything covered in this guide:

1. **What is this project?** – A local, AI-powered study assistant that answers questions based on the content of an uploaded PDF.
2. **Tech stack** – Built with Python, Streamlit, PyPDF, LangChain, sentence-transformers, FAISS, and HuggingFace Transformers.
3. **No API keys required** – All models run locally on your machine; no external services are needed.
4. **Setup in 4 steps** – Install Python → Create & activate a virtual environment → Install dependencies → Run with `streamlit run app.py`.
5. **How it works** – PDF text is extracted, split into chunks, embedded as vectors, and stored in a FAISS index. Questions are matched against chunks using cosine similarity, and the top results are fed to flan-t5-base to generate an answer.
6. **Custom UI** – Includes a polished HTML/CSS/JS chat bubble interface alongside the native Streamlit chat.
7. **Configurable** – Chunk size, overlap, number of retrieved chunks, models, and max tokens can all be adjusted in `app.py`.
8. **Caching** – Re-uploading the same PDF skips reprocessing. Models are loaded once and cached for the session.
9. **Limitations** – Only text-based PDFs are supported, one PDF at a time, no persistent storage across sessions.
10. **Re-running** – After initial setup, just activate the venv and run `streamlit run app.py`.

---

## Running Tests

To test the application, run:

```
.\.venv\Scripts\python.exe -m pytest test_app.py -v
```

This will execute the test file and show detailed output.
