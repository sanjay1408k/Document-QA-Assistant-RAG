# Project Report: Document Q&A Assistant Using Retrieval-Augmented Generation

## 1. Introduction and Problem Statement
Organizations maintain policies, manuals, FAQs, and other documents. Employees may spend significant time locating the exact information they need. This project develops a small Retrieval-Augmented Generation (RAG) system that searches a selected document collection and answers questions in natural language. The system uses open-source components and runs the language model locally through Ollama.

## 2. Objectives
- Load PDF and TXT documents.
- Split long documents into smaller overlapping chunks.
- Convert chunks into numerical embeddings.
- Store and search embeddings in a local vector index.
- Retrieve relevant passages for a user question.
- Generate an answer grounded in retrieved passages.
- Display source filenames so users can verify the answer.

## 3. System Design and Methodology
**Document ingestion:** The application extracts text from PDF files using pypdf and reads TXT files directly.

**Chunking:** Text is normalized and divided into chunks of approximately 800 characters, with 120 characters of overlap. Overlap helps preserve context when a useful sentence lies near a chunk boundary.

**Embedding generation:** The `sentence-transformers/all-MiniLM-L6-v2` model converts each chunk into a dense vector representation.

**Vector database/search:** FAISS `IndexFlatIP` stores the normalized vectors. Since vectors are normalized, inner-product ranking is equivalent to cosine-similarity ranking. The system retrieves the top-k chunks most similar to the question.

**Answer generation:** The retrieved passages and question are passed to the local Ollama model `llama3.2:3b`. The prompt instructs the model to answer only from the supplied context and to state when the documents do not contain the answer.

**User interface:** Streamlit provides document upload, indexing, chat, and source-preview features.

## 4. Technology Stack
| Component | Technology |
|---|---|
| Programming language | Python |
| Document extraction | pypdf |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Vector search | FAISS |
| Local language model | Ollama with Llama 3.2 3B |
| Application interface | Streamlit |

All core components are open-source/free to use. The embedding model is downloaded on first use; Ollama runs the generation model locally.

## 5. Dataset
The demonstration dataset contains five fictional employee-policy documents:
1. Leave Policy
2. IT Security Policy
3. Business Travel Policy
4. Expense Reimbursement FAQ
5. New Employee Onboarding

The documents provide controlled facts for testing retrieval and answer grounding. They are sample content only and do not represent a real organization's policies.

## 6. Testing and Evaluation
A test set of 12 questions is included in `tests/test_questions.csv`. It covers leave entitlement, leave notice, sick leave, password rules, MFA, lost devices, travel approval, meal claims, reimbursement deadlines, and onboarding.

For each question, compare the generated answer with the expected answer. Evaluate:
- **Answer quality:** Are the facts correct and supported by the documents?
- **Retrieval quality:** Did the system retrieve the document passage containing the answer?
- **Grounding:** Does the system avoid adding facts not present in the documents?
- **Source traceability:** Does it show the source filename and retrieved passage?

No numerical accuracy result is claimed in this report because the project has not yet been executed on the target computer and evaluated with its installed model. Record the observed results after running all 12 questions.

## 7. Limitations and Future Enhancements
The current version supports text-based PDF and TXT files; scanned PDFs require OCR. The application is a local prototype and does not include authentication, role-based document permissions, or production deployment. Future work can add DOCX support, OCR, persistent vector storage, chat history export, document-level access control, reranking, and a larger evaluation set.

## 8. Conclusion
The project demonstrates the complete basic RAG workflow: document loading, chunking, embedding, vector retrieval, local LLM generation, and source display. It reduces manual document searching in the selected collection and provides a practical foundation for more advanced document assistants.
