"""
PDF Study Assistant - Backend (Streamlit)
==========================================
This application allows users to upload a PDF, extracts its text,
builds a FAISS vector store from text chunks, and answers questions
using only the information contained in the uploaded document.

Technical stack:
    - Streamlit (web framework & session state)
    - PyPDF (PDF text extraction)
    - LangChain (text splitting)
    - sentence-transformers (embeddings)
    - FAISS (vector similarity search)
    - HuggingFace transformers (answer generation via flan-t5-base)
"""

import hashlib
import json
import streamlit as st
import streamlit.components.v1 as components
from pypdf import PdfReader
from langchain_text_splitters import CharacterTextSplitter
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import faiss
import numpy as np
import os
import pathlib

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CHUNK_SIZE = 1000          # Characters per chunk
CHUNK_OVERLAP = 200        # Overlap between consecutive chunks
TOP_K = 4                  # Number of chunks to retrieve per query
EMBEDDING_MODEL = "all-MiniLM-L6-v2"        # Lightweight sentence-transformer
GENERATION_MODEL = "google/flan-t5-base"     # Free HuggingFace text2text model
MAX_NEW_TOKENS = 512       # Max tokens the model can generate per answer

# Resolve project paths
BASE_DIR = pathlib.Path(__file__).resolve().parent
TEMPLATE_PATH = BASE_DIR / "templates" / "index.html"
STATIC_DIR = BASE_DIR / "static"

# ---------------------------------------------------------------------------
# Streamlit page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="PDF Study Assistant",
    page_icon="📚",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Model loading helpers (cached so they load only once)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading embedding model…")
def load_embedding_model() -> SentenceTransformer:
    """Load and cache the sentence-transformer embedding model."""
    return SentenceTransformer(EMBEDDING_MODEL)


@st.cache_resource(show_spinner="Loading language model…")
def load_generation_pipeline():
    """Load and cache the HuggingFace tokenizer + model for answer generation."""
    tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(GENERATION_MODEL)
    return tokenizer, model

# ---------------------------------------------------------------------------
# PDF processing helpers
# ---------------------------------------------------------------------------

def extract_text_from_pdf(pdf_file) -> str:
    """
    Extract all text from an uploaded PDF file using PyPDF.
    Handles large PDFs by iterating page-by-page.
    """
    reader = PdfReader(pdf_file)
    text_parts: list[str] = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text_parts.append(page_text)
    return "\n".join(text_parts)


def split_text_into_chunks(text: str) -> list[str]:
    """
    Split raw text into overlapping chunks using LangChain's
    CharacterTextSplitter for effective retrieval.
    """
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    return splitter.split_text(text)


def build_faiss_index(chunks: list[str], model: SentenceTransformer):
    """
    Generate embeddings for each chunk and store them in a FAISS index.
    Returns the FAISS index and the numpy embeddings matrix.
    """
    embeddings = model.encode(chunks, show_progress_bar=False, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")

    # Build a flat inner-product index (cosine similarity after normalisation)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    return index, embeddings


def retrieve_relevant_chunks(
    query: str,
    chunks: list[str],
    index: faiss.IndexFlatIP,
    model: SentenceTransformer,
    top_k: int = TOP_K,
) -> list[str]:
    """
    Encode the user query, search FAISS for the top-k most relevant
    chunks, and return them as a list of strings.
    """
    query_vec = model.encode([query], normalize_embeddings=True).astype("float32")
    distances, indices = index.search(query_vec, top_k)
    return [chunks[i] for i in indices[0] if i < len(chunks)]


def generate_answer(question: str, context_chunks: list[str], gen_pipeline) -> str:
    """
    Build a prompt from the retrieved context and the user question,
    then generate an answer using the flan-t5 model.
    The model is instructed to answer ONLY from the provided context.

    gen_pipeline can be a (tokenizer, model) tuple.
    """
    context = "\n\n".join(context_chunks)
    prompt = (
        "You are a helpful study assistant. Answer the question using ONLY the "
        "context below. If the answer is not in the context, say "
        "'I could not find the answer in the uploaded PDF.'\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )
    tokenizer, model = gen_pipeline
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    outputs = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)
    return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

# ---------------------------------------------------------------------------
# Helpers for the custom HTML/JS frontend
# ---------------------------------------------------------------------------

def _file_hash(content: bytes) -> str:
    """Return an MD5 hex digest used for caching embeddings per file."""
    return hashlib.md5(content).hexdigest()


def _read_template() -> str:
    """Read the HTML template and inject CSS / JS."""
    html = TEMPLATE_PATH.read_text(encoding="utf-8")

    css_path = STATIC_DIR / "style.css"
    js_path = STATIC_DIR / "script.js"

    css = css_path.read_text(encoding="utf-8") if css_path.exists() else ""
    js = js_path.read_text(encoding="utf-8") if js_path.exists() else ""

    html = html.replace("/* __INLINE_CSS__ */", css)
    html = html.replace("/* __INLINE_JS__ */", js)

    return html

# ---------------------------------------------------------------------------
# Session-state initialisation
# ---------------------------------------------------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []          # list[dict] with role/content
if "pdf_hash" not in st.session_state:
    st.session_state.pdf_hash = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

# ---------------------------------------------------------------------------
# Sidebar – PDF upload
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("📄 Upload PDF")
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload the PDF you want to study. The assistant will answer "
             "questions based on its content.",
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        current_hash = _file_hash(file_bytes)

        # Only re-process if the file has changed (caching logic)
        if current_hash != st.session_state.pdf_hash:
            with st.spinner("Processing PDF…"):
                # 1. Extract text
                raw_text = extract_text_from_pdf(uploaded_file)
                if not raw_text.strip():
                    st.error("Could not extract text from the PDF. "
                             "It may be image-based or empty.")
                    st.stop()

                # 2. Split into chunks
                chunks = split_text_into_chunks(raw_text)

                # 3. Build FAISS index
                embed_model = load_embedding_model()
                faiss_index, _ = build_faiss_index(chunks, embed_model)

                # 4. Persist in session state
                st.session_state.chunks = chunks
                st.session_state.faiss_index = faiss_index
                st.session_state.pdf_hash = current_hash
                st.session_state.pdf_name = uploaded_file.name
                st.session_state.chat_history = []  # reset chat for new PDF

            st.success(f"✅ **{uploaded_file.name}** processed "
                       f"({len(chunks)} chunks)")
        else:
            st.info(f"📗 **{uploaded_file.name}** already loaded.")

    # Display chunk statistics
    if st.session_state.chunks:
        st.caption(f"Chunks: {len(st.session_state.chunks)} | "
                   f"Model: {GENERATION_MODEL}")

# ---------------------------------------------------------------------------
# Main area – Chat interface
# ---------------------------------------------------------------------------

st.title("📚 PDF Study Assistant")

if not st.session_state.chunks:
    st.info("👈 Upload a PDF from the sidebar to get started.")
    st.stop()

# Render chat history
for msg in st.session_state.chat_history:
    role = msg["role"]
    with st.chat_message(role):
        st.markdown(msg["content"])

# Chat input
user_question = st.chat_input("Ask a question about your PDF…")

if user_question:
    # Append user message
    st.session_state.chat_history.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            embed_model = load_embedding_model()
            gen_pipe = load_generation_pipeline()

            relevant = retrieve_relevant_chunks(
                user_question,
                st.session_state.chunks,
                st.session_state.faiss_index,
                embed_model,
            )
            answer = generate_answer(user_question, relevant, gen_pipe)

        st.markdown(answer)

    # Append assistant message
    st.session_state.chat_history.append({"role": "assistant", "content": answer})

# ---------------------------------------------------------------------------
# Custom HTML/CSS/JS chat overlay (rendered below native Streamlit chat)
# ---------------------------------------------------------------------------
# The custom frontend is embedded as a Streamlit component.  It mirrors
# the chat_history so users see a polished, bubble-styled conversation.

try:
    chat_json = json.dumps(st.session_state.chat_history)
    html_template = _read_template()
    # Inject current chat data into the template
    html_template = html_template.replace("__CHAT_DATA__", chat_json)
    html_template = html_template.replace(
        "__PDF_NAME__",
        st.session_state.pdf_name or "",
    )
    with st.expander("💬 Custom Chat View (HTML/CSS/JS)", expanded=False):
        components.html(html_template, height=620, scrolling=False)
except Exception:
    # Silently skip custom view if template files are missing
    pass
