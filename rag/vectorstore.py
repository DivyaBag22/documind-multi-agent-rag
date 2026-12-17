import hashlib
import json
import math
import os
import re
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytesseract
from pdf2image import convert_from_path
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

from .embeddings import get_embeddings

# Configure Tesseract path from environment if provided, or keep fallback only if it exists
_env_tesseract = os.getenv("TESSERACT_CMD")
_default_tesseract = r"D:\Installer\Tessaract\tesseract.exe"
if _env_tesseract:
    pytesseract.pytesseract.tesseract_cmd = _env_tesseract
elif os.path.exists(_default_tesseract):
    pytesseract.pytesseract.tesseract_cmd = _default_tesseract

CACHE_ROOT = Path(".documind_cache")


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", text.lower())


class HybridRetriever:
    """Combines dense FAISS vector search with Okapi BM25 keyword search via Reciprocal Rank Fusion."""

    def __init__(
        self,
        vectorstore: FAISS,
        chunks: List[Document],
        dense_weight: float = 0.6,
        bm25_weight: float = 0.4,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.vectorstore = vectorstore
        self.chunks = chunks
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.k1 = k1
        self.b = b

        self._doc_tokens = [_tokenize(doc.page_content) for doc in chunks]
        self._doc_freqs = [Counter(tokens) for tokens in self._doc_tokens]
        self._doc_lens = [len(tokens) for tokens in self._doc_tokens]
        self._avg_dl = (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 1.0

        df: Counter = Counter()
        for freq in self._doc_freqs:
            for term in freq:
                df[term] += 1

        num_docs = len(chunks)
        self._idf = {
            term: math.log((num_docs - count + 0.5) / (count + 0.5) + 1.0)
            for term, count in df.items()
        }

        self._chunk_lookup = {
            (
                doc.metadata.get("source", ""),
                doc.metadata.get("page", 0),
                doc.page_content,
            ): idx
            for idx, doc in enumerate(chunks)
        }

    def _bm25_top_indices(
        self,
        query: str,
        top_n: int,
        source_filter: Optional[str] = None,
    ) -> List[int]:
        q_tokens = _tokenize(query)
        if not q_tokens or not self.chunks:
            return []

        scores = []
        for idx, freq in enumerate(self._doc_freqs):
            if source_filter and self.chunks[idx].metadata.get("source") != source_filter:
                continue
            dl = self._doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                tf = freq.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avg_dl))
                score += idf * (tf * (self.k1 + 1.0)) / denom
            if score > 0:
                scores.append((score, idx))

        scores.sort(key=lambda x: x[0], reverse=True)
        return [idx for _, idx in scores[:top_n]]

    def retrieve(
        self,
        query: str,
        k: int = 6,
        source_filter: Optional[str] = None,
        mode: str = "hybrid",
        hyde_query: Optional[str] = None,
    ) -> List[Document]:
        """
        Retrieve top-k chunks.
        - mode='dense': FAISS vector search only (used for A/B benchmarking)
        - mode='hybrid': FAISS + BM25 via Reciprocal Rank Fusion (+ optional HyDE passage fusion)
        """
        if not self.chunks:
            return []

        fetch_k = min(max(k * 3, 15), len(self.chunks))

        # 1. Dense retrieval (FAISS)
        dense_docs = self.vectorstore.similarity_search(
            query,
            k=fetch_k if not source_filter else len(self.chunks),
        )
        if source_filter:
            dense_docs = [d for d in dense_docs if d.metadata.get("source") == source_filter][:fetch_k]

        if mode == "dense":
            return dense_docs[:k]

        rrf_k = 60
        combined_scores: Counter = Counter()

        for rank, doc in enumerate(dense_docs, start=1):
            key = (doc.metadata.get("source", ""), doc.metadata.get("page", 0), doc.page_content)
            idx = self._chunk_lookup.get(key)
            if idx is not None:
                combined_scores[idx] += self.dense_weight / (rrf_k + rank)

        # 2. Optional HyDE dense retrieval
        if hyde_query:
            hyde_docs = self.vectorstore.similarity_search(
                hyde_query,
                k=fetch_k if not source_filter else len(self.chunks),
            )
            if source_filter:
                hyde_docs = [d for d in hyde_docs if d.metadata.get("source") == source_filter][:fetch_k]
            for rank, doc in enumerate(hyde_docs, start=1):
                key = (doc.metadata.get("source", ""), doc.metadata.get("page", 0), doc.page_content)
                idx = self._chunk_lookup.get(key)
                if idx is not None:
                    combined_scores[idx] += 0.35 / (rrf_k + rank)

        # 3. Sparse keyword retrieval (BM25)
        bm25_indices = self._bm25_top_indices(query, top_n=fetch_k, source_filter=source_filter)
        for rank, idx in enumerate(bm25_indices, start=1):
            combined_scores[idx] += self.bm25_weight / (rrf_k + rank)

        if not combined_scores:
            return dense_docs[:k]

        top_indices = [idx for idx, _ in combined_scores.most_common(k)]
        return [self.chunks[idx] for idx in top_indices]


def compute_files_hash(uploaded_files) -> str:
    """Computes a deterministic SHA-256 hash over one or more uploaded files."""
    if not isinstance(uploaded_files, list):
        uploaded_files = [uploaded_files]

    hasher = hashlib.sha256()
    for f in sorted(uploaded_files, key=lambda x: getattr(x, "name", "")):
        f.seek(0)
        hasher.update(getattr(f, "name", "").encode("utf-8"))
        hasher.update(f.read())
        f.seek(0)
    return hasher.hexdigest()[:16]


def save_metadata_cache(cache_key: str, doc_brief: dict, graph_triples: list) -> None:
    cache_dir = CACHE_ROOT / cache_key
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "metadata.json").write_text(
        json.dumps({"doc_brief": doc_brief, "graph_triples": graph_triples}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_metadata_cache(cache_key: str) -> Optional[dict]:
    meta_path = CACHE_ROOT / cache_key / "metadata.json"
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _ocr_single_page(pdf_path: str, page_number_1based: int) -> str:
    images = convert_from_path(
        pdf_path,
        first_page=page_number_1based,
        last_page=page_number_1based,
    )
    return "\n".join(pytesseract.image_to_string(img) for img in images).strip()


def _load_pdf_bytes(raw_bytes: bytes, filename: str) -> Tuple[List[Document], str]:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(raw_bytes)
        tmp_path = tmp_file.name

    try:
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()

        processed_docs: List[Document] = []
        for idx, doc in enumerate(documents):
            text = (doc.page_content or "").strip()
            page_num = doc.metadata.get("page", idx)
            if not text:
                try:
                    text = _ocr_single_page(tmp_path, page_num + 1)
                except Exception:
                    text = ""
            if text:
                processed_docs.append(
                    Document(
                        page_content=text,
                        metadata={**doc.metadata, "page": page_num, "source": filename},
                    )
                )

        if not processed_docs:
            raise ValueError(f"No readable text found in '{filename}'.")

        full_text = "\n\n".join(
            f"[{filename} | Page {doc.metadata.get('page', 0) + 1}]\n{doc.page_content}"
            for doc in processed_docs
        )
        return processed_docs, full_text
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _load_docx_bytes(raw_bytes: bytes, filename: str) -> Tuple[List[Document], str]:
    """Zero-dependency DOCX text extractor (paragraphs + tables) via stdlib zipfile + XML."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp_file:
        tmp_file.write(raw_bytes)
        tmp_path = tmp_file.name

    try:
        paragraphs: List[str] = []
        with zipfile.ZipFile(tmp_path) as zf:
            xml_content = zf.read("word/document.xml")
        root = ET.fromstring(xml_content)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        for p in root.findall(".//w:p", ns):
            texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
            line = "".join(texts).strip()
            if line:
                paragraphs.append(line)

        full_body = "\n\n".join(paragraphs).strip()
        if not full_body:
            raise ValueError(f"No readable text found in '{filename}'.")

        doc = Document(page_content=full_body, metadata={"page": 0, "source": filename})
        return [doc], f"[{filename} | Page 1]\n{full_body}"
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _load_text_bytes(raw_bytes: bytes, filename: str) -> Tuple[List[Document], str]:
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError(f"No readable text found in '{filename}'.")
    doc = Document(page_content=text, metadata={"page": 0, "source": filename})
    return [doc], f"[{filename} | Page 1]\n{text}"


def _load_single_file(uploaded_file) -> Tuple[List[Document], str]:
    uploaded_file.seek(0)
    filename = getattr(uploaded_file, "name", "document.pdf")
    raw_bytes = uploaded_file.read()
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        return _load_pdf_bytes(raw_bytes, filename)
    if ext == ".docx":
        return _load_docx_bytes(raw_bytes, filename)
    if ext in {".txt", ".md", ".markdown"}:
        return _load_text_bytes(raw_bytes, filename)
    raise ValueError(f"Unsupported file format '{ext}'. Please upload PDF, DOCX, TXT, or MD files.")


def _build_faiss_with_retry(
    chunks: List[Document],
    embeddings,
    batch_size: int = 40,
    max_retries: int = 3,
) -> FAISS:
    """
    Embeds chunks in smaller batches with automatic backoff on 429 rate limits
    (Gemini Free Tier allows 100 embed requests/minute).
    """
    vectorstore: Optional[FAISS] = None

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        for attempt in range(max_retries):
            try:
                if vectorstore is None:
                    vectorstore = FAISS.from_documents(documents=batch, embedding=embeddings)
                else:
                    vectorstore.add_documents(batch)
                break
            except Exception as exc:
                msg = str(exc)
                is_rate_limit = "429" in msg or "ResourceExhausted" in msg or "quota" in msg.lower()
                if not is_rate_limit or attempt == max_retries - 1:
                    raise
                delay_match = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
                wait_sec = min(float(delay_match.group(1)) + 2.0, 65.0) if delay_match else 30.0
                time.sleep(wait_sec)

    if vectorstore is None:
        raise ValueError("Failed to build FAISS index.")
    return vectorstore


def create_vectorstore(
    uploaded_files,
    embeddings=None,
    use_cache: bool = True,
) -> Tuple[HybridRetriever, Dict[str, str], int, str, bool]:
    """
    Loads one or more files (PDF, DOCX, TXT, MD), builds/loads a disk-cached FAISS + BM25 HybridRetriever,
    and returns (HybridRetriever, docs_by_file, total_chunks, cache_key, from_cache).
    """
    if not isinstance(uploaded_files, list):
        uploaded_files = [uploaded_files]

    if embeddings is None:
        embeddings = get_embeddings()

    cache_key = compute_files_hash(uploaded_files)
    cache_dir = CACHE_ROOT / cache_key
    faiss_dir = cache_dir / "faiss_index"
    chunks_path = cache_dir / "chunks.json"
    docs_path = cache_dir / "docs_by_file.json"

    # Try instant disk cache reload
    if use_cache and faiss_dir.exists() and chunks_path.exists() and docs_path.exists():
        try:
            vectorstore = FAISS.load_local(
                str(faiss_dir),
                embeddings,
                allow_dangerous_deserialization=True,
            )
            raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
            chunks = [Document(page_content=c["page_content"], metadata=c["metadata"]) for c in raw_chunks]
            docs_by_file = json.loads(docs_path.read_text(encoding="utf-8"))
            retriever = HybridRetriever(vectorstore=vectorstore, chunks=chunks)
            return retriever, docs_by_file, len(chunks), cache_key, True
        except Exception:
            pass

    all_docs: List[Document] = []
    docs_by_file: Dict[str, str] = {}

    for uploaded_file in uploaded_files:
        filename = getattr(uploaded_file, "name", "document.pdf")
        file_docs, file_text = _load_single_file(uploaded_file)
        all_docs.extend(file_docs)
        docs_by_file[filename] = file_text

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(all_docs)

    if not chunks:
        raise ValueError("No chunks created from the uploaded document(s).")

    vectorstore = _build_faiss_with_retry(chunks=chunks, embeddings=embeddings)

    if use_cache:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            vectorstore.save_local(str(faiss_dir))
            chunks_path.write_text(
                json.dumps(
                    [{"page_content": c.page_content, "metadata": c.metadata} for c in chunks],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            docs_path.write_text(
                json.dumps(docs_by_file, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass

    hybrid_retriever = HybridRetriever(vectorstore=vectorstore, chunks=chunks)
    return hybrid_retriever, docs_by_file, len(chunks), cache_key, False
