import streamlit as st
from pathlib import Path
from src.rag_pipeline import RAGPipeline, load_documents_from_uploads

st.set_page_config(page_title="Document Q&A Assistant", page_icon="📚", layout="wide")
st.title("📚 Document Q&A Assistant")
st.caption("Ask questions about your documents using Retrieval-Augmented Generation (RAG).")

with st.sidebar:
    st.header("Settings")
    model = st.text_input("Ollama model", value="llama3.2:3b")
    top_k = st.slider("Retrieved chunks", 1, 8, 4)
    st.markdown("---")
    st.write("**Local requirements**")
    st.code("ollama pull llama3.2:3b\nollama serve", language="bash")

if "pipeline" not in st.session_state:
    st.session_state.pipeline = RAGPipeline(model_name=model)
if "indexed" not in st.session_state:
    st.session_state.indexed = False
if "messages" not in st.session_state:
    st.session_state.messages = []

st.subheader("1. Add documents")
uploaded = st.file_uploader(
    "Upload PDF or TXT files",
    type=["pdf", "txt"],
    accept_multiple_files=True
)
col1, col2 = st.columns([1, 2])
with col1:
    if st.button("Index uploaded documents", type="primary", disabled=not uploaded):
        try:
            docs = load_documents_from_uploads(uploaded)
            st.session_state.pipeline.build_index(docs)
            st.session_state.indexed = True
            st.session_state.messages = []
            st.success(f"Indexed {len(docs)} document(s).")
        except Exception as exc:
            st.error(f"Could not index documents: {exc}")
with col2:
    if st.button("Load included sample documents"):
        sample_dir = Path("data/sample_documents")
        docs = []
        for path in sorted(sample_dir.glob("*.txt")):
            docs.append({"text": path.read_text(encoding="utf-8"), "source": path.name})
        try:
            st.session_state.pipeline.build_index(docs)
            st.session_state.indexed = True
            st.session_state.messages = []
            st.success(f"Indexed {len(docs)} sample documents.")
        except Exception as exc:
            st.error(f"Could not index samples: {exc}")

st.subheader("2. Ask a question")
if not st.session_state.indexed:
    st.info("Upload your own documents or load the included sample documents to begin.")
else:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Sources used"):
                    for source in message["sources"]:
                        st.write(f"**{source['source']}** — similarity {source['score']:.3f}")
                        st.write(source["preview"])
    question = st.chat_input("Ask something from your documents...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating an answer..."):
                try:
                    result = st.session_state.pipeline.ask(question, top_k=top_k)
                    st.markdown(result["answer"])
                    if result["sources"]:
                        with st.expander("Sources used", expanded=True):
                            for source in result["sources"]:
                                st.write(f"**{source['source']}** — similarity {source['score']:.3f}")
                                st.write(source["preview"])
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"]
                    })
                except Exception as exc:
                    st.error(f"Error: {exc}")
