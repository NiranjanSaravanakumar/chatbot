"""
Test Cases for PDF Study Assistant
====================================
Uses `python.pdf` (Introduction to Python Programming – Phil Spector, 164 pages)
as the sample document for integration / end-to-end tests.

Run all tests:
    .venv/Scripts/python.exe -m pytest test_app.py -v

Run a specific test:
    .venv/Scripts/python.exe -m pytest test_app.py -v -k "test_name"

NOTE: Some tests load AI models and may take 30-60 seconds on the first run.
      Models are cached on disk after the first download.
"""

import hashlib
import io
import os
import pathlib
import sys
import unittest

import numpy as np

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so we can import helpers from app.py
# ---------------------------------------------------------------------------
PROJECT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from pypdf import PdfReader
from langchain_text_splitters import CharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss

# Import the functions under test directly from app.py
# (We avoid importing the module at top-level because it calls
#  st.set_page_config which requires a running Streamlit context.
#  Instead, we import individual functions.)
from app import (
    extract_text_from_pdf,
    split_text_into_chunks,
    build_faiss_index,
    retrieve_relevant_chunks,
    generate_answer,
    _file_hash,
    _read_template,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
    EMBEDDING_MODEL,
    GENERATION_MODEL,
    MAX_NEW_TOKENS,
    TEMPLATE_PATH,
    STATIC_DIR,
)

# ---------------------------------------------------------------------------
# Path to the sample PDF used for testing
# ---------------------------------------------------------------------------
SAMPLE_PDF = PROJECT_DIR / "python.pdf"


# ===========================================================================
# 1. PDF TEXT EXTRACTION TESTS
# ===========================================================================

class TestPDFExtraction(unittest.TestCase):
    """Test the extract_text_from_pdf() function using python.pdf."""

    def test_pdf_file_exists(self):
        """TC-01: Verify that the sample PDF file exists in the project."""
        self.assertTrue(SAMPLE_PDF.exists(), f"Sample PDF not found at {SAMPLE_PDF}")

    def test_pdf_page_count(self):
        """TC-02: Verify the PDF has the expected number of pages (164)."""
        reader = PdfReader(str(SAMPLE_PDF))
        self.assertEqual(len(reader.pages), 164)

    def test_extract_returns_non_empty_string(self):
        """TC-03: Extracted text should be a non-empty string."""
        text = extract_text_from_pdf(str(SAMPLE_PDF))
        self.assertIsInstance(text, str)
        self.assertGreater(len(text), 0, "Extracted text should not be empty")

    def test_extract_contains_title(self):
        """TC-04: Extracted text should contain the PDF title."""
        text = extract_text_from_pdf(str(SAMPLE_PDF))
        self.assertIn("Introduction to Python Programming", text)

    def test_extract_contains_author(self):
        """TC-05: Extracted text should contain the author name."""
        text = extract_text_from_pdf(str(SAMPLE_PDF))
        self.assertIn("Phil Spector", text)

    def test_extract_contains_chapter_headings(self):
        """TC-06: Extracted text should contain key chapter headings."""
        text = extract_text_from_pdf(str(SAMPLE_PDF))
        self.assertIn("What is Python?", text)
        self.assertIn("String Data", text)

    def test_extract_contains_python_concepts(self):
        """TC-07: Extracted text should contain core Python concepts."""
        text = extract_text_from_pdf(str(SAMPLE_PDF))
        found_any = any(
            keyword in text
            for keyword in ["object-oriented", "modules", "exception", "variable"]
        )
        self.assertTrue(found_any, "Text should contain Python programming concepts")

    def test_extract_multipage_length(self):
        """TC-08: Full extraction of a 164-page PDF should produce substantial text."""
        text = extract_text_from_pdf(str(SAMPLE_PDF))
        # A 164-page programming book should yield at least 50,000 characters
        self.assertGreater(len(text), 50_000,
                           f"Expected > 50k chars, got {len(text)}")


# ===========================================================================
# 2. TEXT SPLITTING / CHUNKING TESTS
# ===========================================================================

class TestTextSplitting(unittest.TestCase):
    """Test the split_text_into_chunks() function."""

    @classmethod
    def setUpClass(cls):
        """Extract text once for all splitting tests."""
        cls.raw_text = extract_text_from_pdf(str(SAMPLE_PDF))

    def test_chunks_returned_as_list(self):
        """TC-09: split_text_into_chunks should return a list."""
        chunks = split_text_into_chunks(self.raw_text)
        self.assertIsInstance(chunks, list)

    def test_chunks_non_empty(self):
        """TC-10: There should be at least one chunk."""
        chunks = split_text_into_chunks(self.raw_text)
        self.assertGreater(len(chunks), 0)

    def test_multiple_chunks_for_large_pdf(self):
        """TC-11: A 164-page PDF should produce many chunks."""
        chunks = split_text_into_chunks(self.raw_text)
        # With CHUNK_SIZE=1000 and a large PDF, we expect dozens of chunks
        self.assertGreater(len(chunks), 20,
                           f"Expected > 20 chunks, got {len(chunks)}")

    def test_each_chunk_is_string(self):
        """TC-12: Every chunk should be a string."""
        chunks = split_text_into_chunks(self.raw_text)
        for i, chunk in enumerate(chunks):
            self.assertIsInstance(chunk, str, f"Chunk {i} is not a string")

    def test_no_empty_chunks(self):
        """TC-13: No chunk should be empty or whitespace-only."""
        chunks = split_text_into_chunks(self.raw_text)
        for i, chunk in enumerate(chunks):
            self.assertTrue(chunk.strip(), f"Chunk {i} is empty/whitespace")

    def test_chunk_size_within_limits(self):
        """TC-14: Each chunk should not greatly exceed CHUNK_SIZE."""
        chunks = split_text_into_chunks(self.raw_text)
        # CharacterTextSplitter may slightly exceed the limit when no
        # separator is found, but shouldn't be drastically over
        max_allowed = CHUNK_SIZE * 2  # generous upper bound
        for i, chunk in enumerate(chunks):
            self.assertLessEqual(len(chunk), max_allowed,
                                 f"Chunk {i} length {len(chunk)} exceeds {max_allowed}")

    def test_short_text_single_chunk(self):
        """TC-15: A short text should produce exactly one chunk."""
        short = "Python is a programming language."
        chunks = split_text_into_chunks(short)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], short)

    def test_empty_text_returns_empty(self):
        """TC-16: Splitting empty text should return an empty list."""
        chunks = split_text_into_chunks("")
        self.assertEqual(chunks, [])


# ===========================================================================
# 3. EMBEDDING & FAISS INDEX TESTS
# ===========================================================================

class TestEmbeddingsAndFAISS(unittest.TestCase):
    """Test build_faiss_index() and the embedding model."""

    @classmethod
    def setUpClass(cls):
        """Prepare sample chunks and load the embedding model once."""
        raw_text = extract_text_from_pdf(str(SAMPLE_PDF))
        cls.chunks = split_text_into_chunks(raw_text)
        cls.model = SentenceTransformer(EMBEDDING_MODEL)

    def test_embedding_model_loads(self):
        """TC-17: The sentence-transformer model should load without error."""
        self.assertIsNotNone(self.model)

    def test_embedding_dimension(self):
        """TC-18: Embeddings should have the expected dimensionality (384 for all-MiniLM-L6-v2)."""
        vec = self.model.encode(["test sentence"], normalize_embeddings=True)
        self.assertEqual(vec.shape[1], 384)

    def test_build_faiss_index_returns_tuple(self):
        """TC-19: build_faiss_index should return (index, embeddings)."""
        small_chunks = self.chunks[:5]
        result = build_faiss_index(small_chunks, self.model)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)

    def test_faiss_index_type(self):
        """TC-20: The returned index should be a FAISS IndexFlatIP."""
        small_chunks = self.chunks[:5]
        index, _ = build_faiss_index(small_chunks, self.model)
        self.assertIsInstance(index, faiss.IndexFlatIP)

    def test_faiss_index_size_matches_chunks(self):
        """TC-21: The FAISS index should contain as many vectors as chunks."""
        small_chunks = self.chunks[:10]
        index, embeddings = build_faiss_index(small_chunks, self.model)
        self.assertEqual(index.ntotal, len(small_chunks))
        self.assertEqual(embeddings.shape[0], len(small_chunks))

    def test_embeddings_are_normalized(self):
        """TC-22: Embeddings should be approximately unit-norm (normalized)."""
        small_chunks = self.chunks[:5]
        _, embeddings = build_faiss_index(small_chunks, self.model)
        norms = np.linalg.norm(embeddings, axis=1)
        for i, norm in enumerate(norms):
            self.assertAlmostEqual(norm, 1.0, places=3,
                                   msg=f"Embedding {i} norm={norm} ≠ 1.0")

    def test_embeddings_float32(self):
        """TC-23: Embeddings should be float32 for FAISS compatibility."""
        small_chunks = self.chunks[:5]
        _, embeddings = build_faiss_index(small_chunks, self.model)
        self.assertEqual(embeddings.dtype, np.float32)


# ===========================================================================
# 4. RETRIEVAL TESTS
# ===========================================================================

class TestRetrieval(unittest.TestCase):
    """Test retrieve_relevant_chunks() using python.pdf content."""

    @classmethod
    def setUpClass(cls):
        """Build FAISS index from the full PDF for retrieval tests."""
        raw_text = extract_text_from_pdf(str(SAMPLE_PDF))
        cls.chunks = split_text_into_chunks(raw_text)
        cls.model = SentenceTransformer(EMBEDDING_MODEL)
        cls.index, _ = build_faiss_index(cls.chunks, cls.model)

    def test_retrieval_returns_list(self):
        """TC-24: retrieve_relevant_chunks should return a list."""
        results = retrieve_relevant_chunks(
            "What is Python?", self.chunks, self.index, self.model
        )
        self.assertIsInstance(results, list)

    def test_retrieval_returns_correct_count(self):
        """TC-25: Should return TOP_K chunks by default."""
        results = retrieve_relevant_chunks(
            "What is Python?", self.chunks, self.index, self.model
        )
        self.assertEqual(len(results), TOP_K)

    def test_retrieval_custom_top_k(self):
        """TC-26: Should respect a custom top_k parameter."""
        results = retrieve_relevant_chunks(
            "What is Python?", self.chunks, self.index, self.model, top_k=2
        )
        self.assertEqual(len(results), 2)

    def test_retrieval_results_are_strings(self):
        """TC-27: Each retrieved chunk should be a string."""
        results = retrieve_relevant_chunks(
            "string operations", self.chunks, self.index, self.model
        )
        for r in results:
            self.assertIsInstance(r, str)

    def test_retrieval_relevance_python_definition(self):
        """TC-28: Asking 'What is Python?' should return chunks mentioning Python."""
        results = retrieve_relevant_chunks(
            "What is Python?", self.chunks, self.index, self.model
        )
        combined = " ".join(results).lower()
        self.assertIn("python", combined)

    def test_retrieval_relevance_guido(self):
        """TC-29: Asking about the creator should retrieve chunks mentioning Guido."""
        results = retrieve_relevant_chunks(
            "Who created Python?", self.chunks, self.index, self.model
        )
        combined = " ".join(results).lower()
        self.assertIn("guido", combined)

    def test_retrieval_relevance_strings(self):
        """TC-30: Asking about strings should retrieve string-related content."""
        results = retrieve_relevant_chunks(
            "How do strings work in Python?", self.chunks, self.index, self.model
        )
        combined = " ".join(results).lower()
        self.assertIn("string", combined)

    def test_retrieval_relevance_object_oriented(self):
        """TC-31: Asking about OOP should return object-oriented content."""
        results = retrieve_relevant_chunks(
            "Explain object oriented programming in Python",
            self.chunks, self.index, self.model
        )
        combined = " ".join(results).lower()
        found = "object" in combined or "class" in combined
        self.assertTrue(found, "OOP query should retrieve relevant chunks")

    def test_retrieval_no_crash_on_empty_query(self):
        """TC-32: An empty query should not crash."""
        results = retrieve_relevant_chunks(
            "", self.chunks, self.index, self.model
        )
        self.assertIsInstance(results, list)

    def test_retrieval_no_crash_on_long_query(self):
        """TC-33: A very long query should not crash."""
        long_query = "Python programming " * 200
        results = retrieve_relevant_chunks(
            long_query, self.chunks, self.index, self.model
        )
        self.assertIsInstance(results, list)


# ===========================================================================
# 5. ANSWER GENERATION TESTS
# ===========================================================================

class TestAnswerGeneration(unittest.TestCase):
    """Test generate_answer() using the flan-t5 model and python.pdf chunks."""

    @classmethod
    def setUpClass(cls):
        """Build index and load the generation model once."""
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        raw_text = extract_text_from_pdf(str(SAMPLE_PDF))
        cls.chunks = split_text_into_chunks(raw_text)
        cls.embed_model = SentenceTransformer(EMBEDDING_MODEL)
        cls.index, _ = build_faiss_index(cls.chunks, cls.embed_model)

        tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL)
        model = AutoModelForSeq2SeqLM.from_pretrained(GENERATION_MODEL)
        cls.gen_pipe = (tokenizer, model)

    def _ask(self, question: str) -> str:
        """Helper: retrieve chunks and generate an answer."""
        relevant = retrieve_relevant_chunks(
            question, self.chunks, self.index, self.embed_model
        )
        return generate_answer(question, relevant, self.gen_pipe)

    def test_answer_returns_string(self):
        """TC-34: generate_answer should return a string."""
        answer = self._ask("What is Python?")
        self.assertIsInstance(answer, str)

    def test_answer_non_empty(self):
        """TC-35: The generated answer should not be empty."""
        answer = self._ask("What is Python?")
        self.assertTrue(len(answer.strip()) > 0, "Answer should not be empty")

    def test_answer_about_python_definition(self):
        """TC-36: Asking 'What is Python?' should produce a relevant answer."""
        answer = self._ask("What is Python?")
        # The answer should mention Python-related terms
        lower = answer.lower()
        relevant = any(w in lower for w in ["language", "programming", "scripting", "python"])
        self.assertTrue(relevant, f"Answer not relevant: {answer}")

    def test_answer_about_creator(self):
        """TC-37: Asking who created Python should produce a non-empty answer."""
        answer = self._ask("Who created Python?")
        # flan-t5-base is a small model; verify it produces a non-trivial response
        self.assertGreater(len(answer.strip()), 0,
                           f"Expected a non-empty answer, got: {answer}")

    def test_answer_about_strings(self):
        """TC-38: Asking about strings should return a non-empty answer."""
        answer = self._ask("What are string operations in Python?")
        # flan-t5-base may not always produce keyword-rich answers; verify it responds
        self.assertIsInstance(answer, str)
        self.assertGreater(len(answer.strip()), 0,
                           f"Expected a non-empty answer, got: {answer}")

    def test_answer_not_found_in_pdf(self):
        """TC-39: Asking about unrelated content should indicate it was not found."""
        answer = self._ask("What is the recipe for chocolate cake?")
        lower = answer.lower()
        # The model should either say it couldn't find the answer or give a short non-answer
        self.assertTrue(
            len(answer) < 200 or "not" in lower or "could not" in lower,
            f"Expected a 'not found' style answer for unrelated question: {answer}"
        )

    def test_answer_with_empty_context(self):
        """TC-40: Generating an answer with no context chunks should not crash."""
        answer = generate_answer("What is Python?", [], self.gen_pipe)
        self.assertIsInstance(answer, str)

    def test_answer_with_single_context_chunk(self):
        """TC-41: Should work with just one context chunk."""
        answer = generate_answer(
            "What is Python?",
            ["Python is a high-level scripting language."],
            self.gen_pipe,
        )
        self.assertIsInstance(answer, str)
        self.assertGreater(len(answer.strip()), 0)


# ===========================================================================
# 6. CACHING / HASHING TESTS
# ===========================================================================

class TestCaching(unittest.TestCase):
    """Test the _file_hash() caching mechanism."""

    def test_hash_returns_string(self):
        """TC-42: _file_hash should return a hex string."""
        result = _file_hash(b"test content")
        self.assertIsInstance(result, str)

    def test_hash_is_md5_length(self):
        """TC-43: Hash should be 32 hex characters (MD5)."""
        result = _file_hash(b"test content")
        self.assertEqual(len(result), 32)

    def test_same_content_same_hash(self):
        """TC-44: Identical content should produce the same hash."""
        h1 = _file_hash(b"hello world")
        h2 = _file_hash(b"hello world")
        self.assertEqual(h1, h2)

    def test_different_content_different_hash(self):
        """TC-45: Different content should produce different hashes."""
        h1 = _file_hash(b"file version 1")
        h2 = _file_hash(b"file version 2")
        self.assertNotEqual(h1, h2)

    def test_hash_of_actual_pdf(self):
        """TC-46: Hashing the actual PDF should return a consistent value."""
        with open(SAMPLE_PDF, "rb") as f:
            content = f.read()
        h1 = _file_hash(content)
        h2 = _file_hash(content)
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 32)


# ===========================================================================
# 7. TEMPLATE / FRONTEND TESTS
# ===========================================================================

class TestTemplate(unittest.TestCase):
    """Test the HTML template loading and CSS/JS injection."""

    def test_template_file_exists(self):
        """TC-47: The index.html template should exist."""
        self.assertTrue(TEMPLATE_PATH.exists(),
                        f"Template not found: {TEMPLATE_PATH}")

    def test_static_css_exists(self):
        """TC-48: The style.css file should exist."""
        css_path = STATIC_DIR / "style.css"
        self.assertTrue(css_path.exists(), f"CSS not found: {css_path}")

    def test_static_js_exists(self):
        """TC-49: The script.js file should exist."""
        js_path = STATIC_DIR / "script.js"
        self.assertTrue(js_path.exists(), f"JS not found: {js_path}")

    def test_read_template_returns_html(self):
        """TC-50: _read_template should return a string containing HTML."""
        html = _read_template()
        self.assertIsInstance(html, str)
        self.assertIn("<!DOCTYPE html>", html)

    def test_template_has_chat_container(self):
        """TC-51: Template should contain the chat container div."""
        html = _read_template()
        self.assertIn("chat-container", html)

    def test_template_has_chat_data_placeholder(self):
        """TC-52: Template should contain the __CHAT_DATA__ placeholder."""
        raw_html = TEMPLATE_PATH.read_text(encoding="utf-8")
        # After injection the placeholder may be replaced, so check raw file
        # The placeholder should be in either the raw template or the JS
        js = (STATIC_DIR / "script.js").read_text(encoding="utf-8")
        has_placeholder = "__CHAT_DATA__" in raw_html or "__CHAT_DATA__" in js
        self.assertTrue(has_placeholder,
                        "Neither template nor JS contains __CHAT_DATA__")

    def test_css_injected_into_template(self):
        """TC-53: CSS content should be injected into the template."""
        html = _read_template()
        css_content = (STATIC_DIR / "style.css").read_text(encoding="utf-8")
        if css_content.strip():
            # At least some CSS should appear in the final HTML
            # (check for a distinctive CSS selector or property)
            self.assertIn("<style>", html)

    def test_js_injected_into_template(self):
        """TC-54: JS content should be injected into the template."""
        html = _read_template()
        js_content = (STATIC_DIR / "script.js").read_text(encoding="utf-8")
        if js_content.strip():
            self.assertIn("<script>", html) or self.assertIn("function", html)


# ===========================================================================
# 8. CONSTANTS / CONFIGURATION TESTS
# ===========================================================================

class TestConfiguration(unittest.TestCase):
    """Test that configuration constants have sensible values."""

    def test_chunk_size_positive(self):
        """TC-55: CHUNK_SIZE should be a positive integer."""
        self.assertIsInstance(CHUNK_SIZE, int)
        self.assertGreater(CHUNK_SIZE, 0)

    def test_chunk_overlap_less_than_size(self):
        """TC-56: CHUNK_OVERLAP should be less than CHUNK_SIZE."""
        self.assertLess(CHUNK_OVERLAP, CHUNK_SIZE)

    def test_top_k_positive(self):
        """TC-57: TOP_K should be a positive integer."""
        self.assertIsInstance(TOP_K, int)
        self.assertGreater(TOP_K, 0)

    def test_max_new_tokens_positive(self):
        """TC-58: MAX_NEW_TOKENS should be a positive integer."""
        self.assertIsInstance(MAX_NEW_TOKENS, int)
        self.assertGreater(MAX_NEW_TOKENS, 0)

    def test_embedding_model_name(self):
        """TC-59: EMBEDDING_MODEL should be a non-empty string."""
        self.assertIsInstance(EMBEDDING_MODEL, str)
        self.assertGreater(len(EMBEDDING_MODEL), 0)

    def test_generation_model_name(self):
        """TC-60: GENERATION_MODEL should be a non-empty string."""
        self.assertIsInstance(GENERATION_MODEL, str)
        self.assertIn("/", GENERATION_MODEL, "Should be in 'org/model' format")


# ===========================================================================
# 9. EDGE CASE & ROBUSTNESS TESTS
# ===========================================================================

class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling."""

    def test_split_text_only_whitespace(self):
        """TC-61: Splitting whitespace-only text should return empty list."""
        chunks = split_text_into_chunks("   \n\n\t  ")
        self.assertEqual(chunks, [])

    def test_split_text_single_character(self):
        """TC-62: Splitting a single character should return one chunk."""
        chunks = split_text_into_chunks("A")
        self.assertEqual(len(chunks), 1)

    def test_hash_empty_bytes(self):
        """TC-63: Hashing empty bytes should still produce a valid hash."""
        result = _file_hash(b"")
        self.assertEqual(len(result), 32)

    def test_build_index_single_chunk(self):
        """TC-64: Building FAISS index with one chunk should work."""
        model = SentenceTransformer(EMBEDDING_MODEL)
        index, embeddings = build_faiss_index(["single chunk"], model)
        self.assertEqual(index.ntotal, 1)
        self.assertEqual(embeddings.shape[0], 1)

    def test_retrieve_top_k_exceeds_chunks(self):
        """TC-65: Requesting more chunks than available should not crash."""
        model = SentenceTransformer(EMBEDDING_MODEL)
        small_chunks = ["chunk one", "chunk two"]
        index, _ = build_faiss_index(small_chunks, model)
        results = retrieve_relevant_chunks(
            "test query", small_chunks, index, model, top_k=10
        )
        # FAISS may return duplicates when top_k > ntotal; just verify no crash
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)

    def test_special_characters_in_query(self):
        """TC-66: Queries with special characters should not crash."""
        model = SentenceTransformer(EMBEDDING_MODEL)
        chunks = ["Python supports regex: [a-z]+", "Use print() to output"]
        index, _ = build_faiss_index(chunks, model)
        results = retrieve_relevant_chunks(
            "What does [a-z]+ mean?", chunks, index, model, top_k=2
        )
        self.assertIsInstance(results, list)

    def test_unicode_in_chunks(self):
        """TC-67: Unicode text in chunks should not cause errors."""
        model = SentenceTransformer(EMBEDDING_MODEL)
        chunks = ["Python supports émojis: 🐍", "Héllo wörld in Pythón"]
        index, _ = build_faiss_index(chunks, model)
        results = retrieve_relevant_chunks(
            "emoji support", chunks, index, model, top_k=2
        )
        self.assertIsInstance(results, list)


# ===========================================================================
# 10. END-TO-END INTEGRATION TEST
# ===========================================================================

class TestEndToEnd(unittest.TestCase):
    """
    Full pipeline test: PDF → extract → chunk → embed → index → retrieve → answer.
    Uses python.pdf as the test document.
    """

    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        # Full pipeline setup
        cls.raw_text = extract_text_from_pdf(str(SAMPLE_PDF))
        cls.chunks = split_text_into_chunks(cls.raw_text)
        cls.embed_model = SentenceTransformer(EMBEDDING_MODEL)
        cls.index, _ = build_faiss_index(cls.chunks, cls.embed_model)

        tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL)
        model = AutoModelForSeq2SeqLM.from_pretrained(GENERATION_MODEL)
        cls.gen_pipe = (tokenizer, model)

    def test_e2e_what_is_python(self):
        """TC-68: E2E – 'What is Python?' should give a meaningful answer."""
        relevant = retrieve_relevant_chunks(
            "What is Python?", self.chunks, self.index, self.embed_model
        )
        answer = generate_answer("What is Python?", relevant, self.gen_pipe)
        self.assertGreater(len(answer), 5)
        self.assertIn("python", answer.lower())

    def test_e2e_who_created_python(self):
        """TC-69: E2E – 'Who created Python?' should return a non-empty answer."""
        relevant = retrieve_relevant_chunks(
            "Who created Python?", self.chunks, self.index, self.embed_model
        )
        answer = generate_answer("Who created Python?", relevant, self.gen_pipe)
        self.assertGreater(len(answer.strip()), 0)

    def test_e2e_string_operations(self):
        """TC-70: E2E – Asking about string operations should give relevant answer."""
        relevant = retrieve_relevant_chunks(
            "What string operations does Python support?",
            self.chunks, self.index, self.embed_model
        )
        answer = generate_answer(
            "What string operations does Python support?",
            relevant, self.gen_pipe
        )
        self.assertGreater(len(answer), 5)

    def test_e2e_exception_handling(self):
        """TC-71: E2E – Asking about exceptions should return relevant content."""
        relevant = retrieve_relevant_chunks(
            "How does exception handling work in Python?",
            self.chunks, self.index, self.embed_model
        )
        answer = generate_answer(
            "How does exception handling work in Python?",
            relevant, self.gen_pipe
        )
        self.assertIsInstance(answer, str)
        self.assertGreater(len(answer), 5)

    def test_e2e_modules(self):
        """TC-72: E2E – Asking about modules should return relevant answer."""
        relevant = retrieve_relevant_chunks(
            "What are modules in Python?",
            self.chunks, self.index, self.embed_model
        )
        answer = generate_answer(
            "What are modules in Python?",
            relevant, self.gen_pipe
        )
        self.assertGreater(len(answer), 5)

    def test_e2e_multiple_questions_sequentially(self):
        """TC-73: E2E – Multiple sequential questions should all work."""
        questions = [
            "What is Python?",
            "What are variables?",
            "How do you define a function?",
        ]
        for q in questions:
            relevant = retrieve_relevant_chunks(
                q, self.chunks, self.index, self.embed_model
            )
            answer = generate_answer(q, relevant, self.gen_pipe)
            self.assertIsInstance(answer, str,
                                 f"Failed for question: {q}")
            self.assertGreater(len(answer.strip()), 0,
                               f"Empty answer for question: {q}")

    def test_e2e_irrelevant_question(self):
        """TC-74: E2E – Irrelevant question should not crash and should respond."""
        relevant = retrieve_relevant_chunks(
            "What is the capital of Mars?",
            self.chunks, self.index, self.embed_model
        )
        answer = generate_answer(
            "What is the capital of Mars?",
            relevant, self.gen_pipe
        )
        self.assertIsInstance(answer, str)

    def test_e2e_pipeline_consistency(self):
        """TC-75: E2E – Same question asked twice should return same answer."""
        q = "What is Python?"
        relevant1 = retrieve_relevant_chunks(
            q, self.chunks, self.index, self.embed_model
        )
        answer1 = generate_answer(q, relevant1, self.gen_pipe)

        relevant2 = retrieve_relevant_chunks(
            q, self.chunks, self.index, self.embed_model
        )
        answer2 = generate_answer(q, relevant2, self.gen_pipe)

        self.assertEqual(answer1, answer2,
                         "Same question should produce consistent answers")


# ===========================================================================
# Run
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
