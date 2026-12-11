from io import BytesIO
from typing import List, Dict
import requests
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_URL = "http://localhost:11434/api/generate"

def load_documents_from_uploads(uploaded_files):
    documents = []
    for file in uploaded_files:
        name = file.name
        raw = file.getvalue()
        if name.lower().endswith(".pdf"):
            reader = PdfReader(BytesIO(raw))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        elif name.lower().endswith(".txt"):
            text = raw.decode("utf-8", errors="replace")
        else:
            continue
        if text.strip():
            documents.append({"text": text, "source": name})
    if not documents:
        raise ValueError("No readable text found. Try text-based PDF or TXT files.")
    return documents

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> List[str]:
    """Split text into overlapping character chunks, preferring sentence boundaries."""
    text = " ".join(text.split())
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(". ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks

class RAGPipeline:
    def __init__(self, model_name="llama3.2:3b"):
        self.model_name = model_name
        self.embedder = None
        self.index = None
        self.chunks = []

    def _load_embedder(self):
        if self.embedder is None:
            self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        return self.embedder

    def build_index(self, documents: List[Dict[str, str]]):
        chunks = []
        for doc in documents:
            for number, chunk in enumerate(chunk_text(doc["text"])):
                chunks.append({
                    "text": chunk,
                    "source": doc["source"],
                    "chunk": number + 1
                })
        if not chunks:
            raise ValueError("Documents did not contain usable text.")
        model = self._load_embedder()
        vectors = model.encode(
            [item["text"] for item in chunks],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        ).astype("float32")
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        self.index = index
        self.chunks = chunks

    def retrieve(self, question: str, top_k=4):
        if self.index is None:
            raise RuntimeError("Please index documents first.")
        query_vector = self._load_embedder().encode(
            [question], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        scores, indices = self.index.search(query_vector, min(top_k, len(self.chunks)))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                item = self.chunks[int(idx)].copy()
                item["score"] = float(score)
                results.append(item)
        return results

    def ask(self, question: str, top_k=4):
        retrieved = self.retrieve(question, top_k)
        context = "\n\n".join(
            f"[Source: {item['source']} | Chunk: {item['chunk']}]\n{item['text']}"
            for item in retrieved
        )
        prompt = f"""You are a document question-answering assistant.
Answer the user's question using ONLY the context below.
If the context does not contain the answer, say: "I could not find this information in the provided documents."
Do not invent policies, dates, numbers, or facts. Keep the answer clear and concise.
Mention the source filename(s) that support the answer.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""
        response = requests.post(
            OLLAMA_URL,
            json={"model": self.model_name, "prompt": prompt, "stream": False},
            timeout=180
        )
        response.raise_for_status()
        answer = response.json().get("response", "").strip()
        sources = [{
            "source": item["source"],
            "score": item["score"],
            "preview": item["text"][:350] + ("..." if len(item["text"]) > 350 else "")
        } for item in retrieved]
        return {"answer": answer, "sources": sources}
