# Document Q&A Assistant Using RAG

A local, open-source Retrieval-Augmented Generation application. It indexes PDF/TXT documents, retrieves relevant text using embeddings + FAISS, and asks a local Ollama language model to answer from the retrieved evidence.

## Features
- Upload multiple PDF and TXT documents.
- Extract text and split it into overlapping chunks.
- Generate embeddings with `all-MiniLM-L6-v2`.
- Store/search vectors locally with FAISS.
- Generate grounded answers with Ollama (`llama3.2:3b` by default).
- Show source filenames and retrieved text previews.
- Includes a small sample employee-policy knowledge base and a 12-question evaluation set.

## Technology
Python, Streamlit, pypdf, sentence-transformers, FAISS, Ollama, Llama 3.2 3B.

## Requirements
- Python 3.10–3.12 recommended.
- 8 GB RAM recommended; model speed depends on hardware.
- Internet is needed the first time to download Python packages and the embedding model. After downloads, inference runs locally.
- Ollama installed locally.

## Setup (Windows PowerShell)
```powershell
cd Document_QA_Assistant_RAG
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install and start Ollama, then download the model:
```powershell
ollama pull llama3.2:3b
ollama serve
```
Keep Ollama running in a separate terminal. In another terminal:
```powershell
streamlit run app.py
```
Open the local address printed by Streamlit (usually `http://localhost:8501`).

## How to use
1. Click **Load included sample documents**, or upload your own PDF/TXT files.
2. Wait until indexing completes.
3. Ask a question in the chat box.
4. Review the answer and expand **Sources used** to inspect retrieved evidence.

## Project workflow
1. Document ingestion: PDF/TXT text extraction.
2. Chunking: 800-character chunks with 120-character overlap.
3. Embedding: `all-MiniLM-L6-v2` converts chunks into dense vectors.
4. Vector indexing: FAISS `IndexFlatIP`; vectors are normalized, so inner product acts as cosine similarity.
5. Retrieval: retrieve top-k most similar chunks for a question.
6. Generation: Ollama receives the question plus retrieved context and generates a grounded response.
7. Display: Streamlit displays the answer and source evidence.

## Evaluation
Use `tests/test_questions.csv` as the manual evaluation set. Ask each question in the app and compare the response with the expected answer. The model's wording may differ, but the facts should match. For questions not answered by the documents, it should explicitly say the information was not found.

## Limitations
- Scanned/image-only PDFs need OCR before indexing.
- This demo does not implement user authentication, access permissions, or production-grade document security.
- Retrieval quality depends on document quality, chunk size, and top-k.
- Local LLM output can vary. Always verify important answers against the cited source text.
- The sample policy documents are fictional demonstration content, not real company policies.

## Troubleshooting
- **Ollama connection error:** make sure `ollama serve` is running.
- **Model not found:** run `ollama pull llama3.2:3b` and ensure the model name in the sidebar matches.
- **PDF has no text:** it may be scanned; convert it with OCR or use a text-based PDF.
- **Installation errors:** use Python 3.10–3.12 in a fresh virtual environment.
