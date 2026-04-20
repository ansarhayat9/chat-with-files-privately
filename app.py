"""
phase_3.py — RAG Chatbot with File Upload
-----------------------------------------
Features:
  • Upload PDF, DOCX, and TXT files (multiple at once)
  • Builds a per-session FAISS vector store from your documents
  • Saves the FAISS index locally (in the same project folder)
  • Streams responses from Groq (llama-3.1-8b-instant)
  • Shows source citations for every answer
  • Ultra-high contrast cyberpunk-inspired UI colors
  • Clear chat / clear documents controls in sidebar
"""

# ── Standard library ──────────────────────────────────────────────────────────
import os
import io
import time
import json
import shutil
import warnings
import logging
import tempfile

# ── Third-party ───────────────────────────────────────────────────────────────
import streamlit as st
from dotenv import load_dotenv

# ── LangChain ─────────────────────────────────────────────────────────────────
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document

# ── Silence noisy loggers ─────────────────────────────────────────────────────
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

# ── Load environment variables ────────────────────────────────────────────────
load_dotenv()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Page config & global CSS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject ultra-high contrast dark-mode CSS
st.markdown("""
<style>
/* ── Google Font ────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;800&display=swap');

/* ── Root tokens ────────────────────────────── */
:root {
    --bg-primary:   #09090b;       /* Extremely dark background */
    --bg-secondary: #18181b;       /* Slightly lighter panel background */
    --bg-glass:     rgba(255, 255, 255, 0.05);
    --border:       rgba(255, 255, 255, 0.15);
    --accent:       #06b6d4;       /* Bright Cyan */
    --accent-2:     #8b5cf6;       /* Bright Purple */
    --accent-glow:  rgba(6, 182, 212, 0.5);
    --text-primary: #ffffff;       /* Pure white text for max visibility */
    --text-muted:   #a1a1aa;       /* Lighter muted text */
    --user-bubble:  rgba(6, 182, 212, 0.15);
    --bot-bubble:   rgba(139, 92, 246, 0.15);
    --radius:       12px;
}

/* ── Global reset ───────────────────────────── */
html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg-primary) !important;
    font-family: 'Inter', sans-serif !important;
    color: var(--text-primary) !important;
}

/* ── Main content area ──────────────────────── */
[data-testid="stMain"] {
    background: radial-gradient(circle at top right, #111822 0%, #09090b 70%) !important;
}

/* ── Sidebar ────────────────────────────────── */
[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] * {
    color: var(--text-primary) !important;
}

/* ── File uploader ──────────────────────────── */
[data-testid="stFileUploader"] {
    background: #000000 !important;
    border: 2px dashed var(--accent) !important;
    border-radius: var(--radius) !important;
    padding: 12px !important;
    transition: all 0.3s ease !important;
}

[data-testid="stFileUploader"]:hover {
    border-color: var(--accent-2) !important;
    box-shadow: 0 0 15px var(--accent-glow) !important;
}

[data-testid="stFileUploader"] section {
    color: var(--text-primary) !important;
}

/* ── Chat messages ──────────────────────────── */
[data-testid="stChatMessage"] {
    background: rgba(0, 0, 0, 0.3) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    backdrop-filter: blur(10px) !important;
    margin-bottom: 16px !important;
    padding: 16px 20px !important;
    color: var(--text-primary) !important;
}

[data-testid="stChatMessage"][data-testid*="user"] {
    border-left: 4px solid var(--accent) !important;
    background: var(--user-bubble) !important;
}

[data-testid="stChatMessage"][data-testid*="assistant"] {
    border-left: 4px solid var(--accent-2) !important;
    background: var(--bot-bubble) !important;
}

[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] div {
    color: var(--text-primary) !important;
    line-height: 1.6 !important;
    font-size: 1rem !important;
}

/* ── Chat input bar ─────────────────────────── */
[data-testid="stChatInput"] {
    background: #000000 !important;
    border: 2px solid var(--accent) !important;
    border-radius: 8px !important;
    box-shadow: 0 0 15px var(--accent-glow) !important;
}

[data-testid="stChatInput"] textarea {
    color: #ffffff !important;
    background: transparent !important;
    font-size: 1.1rem !important;
}
[data-testid="stChatInput"] button {
    color: var(--accent) !important;
}

/* ── Buttons ────────────────────────────────── */
.stButton > button {
    background: linear-gradient(90deg, var(--accent), var(--accent-2)) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 10px 20px !important;
    font-weight: 800 !important;
    text-transform: uppercase !important;
    letter-spacing: 1px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(139, 92, 246, 0.4) !important;
}

.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(6, 182, 212, 0.6) !important;
    filter: brightness(1.2);
}

/* ── Expander (source citations) ────────────── */
[data-testid="stExpander"] {
    background: #000000 !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}
[data-testid="stExpander"] p {
    color: var(--text-primary) !important;
}

/* ── Divider ────────────────────────────────── */
hr {
    border-color: var(--border) !important;
    margin: 20px 0 !important;
}

/* ── Spinner ────────────────────────────────── */
[data-testid="stSpinner"] > div {
    border-top-color: var(--accent) !important;
}

/* ── Badge pill ─────────────────────────────── */
.badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 4px;
    font-size: 0.8rem;
    font-weight: 800;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}
.badge-purple { background: rgba(139, 92, 246, 0.2); color: #c4b5fd; border: 1px solid #8b5cf6; }
.badge-cyan   { background: rgba(6, 182, 212, 0.2); color: #67e8f9; border: 1px solid #06b6d4; }
.badge-pink   { background: rgba(236, 72, 153, 0.2); color: #f9a8d4; border: 1px solid #ec4899; }
</style>
""", unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Constants
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MODEL_NAME       = "llama-3.1-8b-instant"
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"
CHUNK_SIZE       = 1000
CHUNK_OVERLAP    = 150
TOP_K            = 4
ALLOWED_TYPES    = ["pdf", "txt", "docx"]
FAISS_DB_DIR     = "./faiss_local_db"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Session-state & DB Initialisation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def load_local_vectorstore():
    """Load FAISS vectorstore from the local project folder if it exists."""
    if os.path.exists(FAISS_DB_DIR):
        try:
            return FAISS.load_local(FAISS_DB_DIR, get_embeddings(), allow_dangerous_deserialization=True)
        except Exception:
            return None
    return None

def load_processed_files():
    """Load the list of already processed files from the local DB folder."""
    record_path = os.path.join(FAISS_DB_DIR, "processed_files.json")
    if os.path.exists(record_path):
        try:
            with open(record_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return []

def _init_state():
    if "vectorstore" not in st.session_state:
        st.session_state["vectorstore"] = load_local_vectorstore()
    if "processed_files" not in st.session_state:
        st.session_state["processed_files"] = load_processed_files()
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

# Initialize state immediately
_init_state()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Helpers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@st.cache_resource(show_spinner=False)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load the embedding model once for the whole server lifetime."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_documents_from_upload(uploaded_file) -> list[Document]:
    """
    Parse an uploaded Streamlit file object into a list of LangChain Documents.
    Supports PDF, TXT, and DOCX.
    """
    filename  = uploaded_file.name
    extension = filename.rsplit(".", 1)[-1].lower()
    docs: list[Document] = []

    # Write to a NamedTemporaryFile so loaders get a real path
    suffix = f".{extension}"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    try:
        if extension == "pdf":
            loader = PyPDFLoader(tmp_path)
            docs   = loader.load()

        elif extension == "txt":
            loader = TextLoader(tmp_path, encoding="utf-8")
            docs   = loader.load()

        elif extension == "docx":
            # python-docx — manual extraction
            import docx as _docx
            document = _docx.Document(tmp_path)
            full_text = "\n".join(p.text for p in document.paragraphs if p.text.strip())
            docs = [Document(page_content=full_text, metadata={"source": filename})]

        # Tag every chunk with the original filename
        for doc in docs:
            doc.metadata.setdefault("source", filename)

    finally:
        os.unlink(tmp_path)   # clean up temp file

    return docs


def build_or_update_vectorstore(new_docs: list[Document]) -> None:
    """
    Chunk `new_docs`, add them to the FAISS vectorstore, and save it locally
    in the same folder as the script.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(new_docs)
    embeddings = get_embeddings()

    # Update in-memory vectorstore
    if st.session_state.vectorstore is None:
        st.session_state.vectorstore = FAISS.from_documents(chunks, embeddings)
    else:
        st.session_state.vectorstore.add_documents(chunks)
    
    # Save the updated chunks exactly where the app is running!
    os.makedirs(FAISS_DB_DIR, exist_ok=True)
    st.session_state.vectorstore.save_local(FAISS_DB_DIR)

    # Save the file list
    record_path = os.path.join(FAISS_DB_DIR, "processed_files.json")
    with open(record_path, "w", encoding="utf-8") as f:
        json.dump(st.session_state.processed_files, f)


def make_rag_chain(llm):
    """Build the retrieval-augmented generation chain."""
    system_prompt = (
        "You are an expert AI assistant. Use the retrieved context below to answer "
        "the user's question as accurately and concisely as possible. "
        "If the context does not contain enough information, say so honestly — "
        "do not make up facts. Start the answer directly without small talk.\n\n"
        "Context:\n{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human",  "{input}"),
    ])
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    retriever = st.session_state.vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K},
    )
    return create_retrieval_chain(retriever, question_answer_chain)


def make_llm_chain(llm):
    """Fallback: plain LLM chain when no docs are loaded."""
    prompt = ChatPromptTemplate.from_template(
        "You are a very smart AI assistant. Answer the following question accurately "
        "and concisely. Start the answer directly. No small talk please.\n\n"
        "Question: {input}"
    )
    return prompt | llm | StrOutputParser()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Sidebar
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 12px 0 4px 0;">
        <span style="font-size:2.8rem;">🔌</span>
        <h2 style="margin:4px 0 0 0; font-weight:800; font-size:1.5rem;
                   background: linear-gradient(90deg,#06b6d4,#8b5cf6);
                   -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                   text-transform: uppercase; letter-spacing: 1px;">
            Nexus RAG
        </h2>
        <p style="color:#a1a1aa; font-size:0.85rem; margin:6px 0 0 0;">
            Powered by Groq & FAISS Local
        </p>
    </div>
    <hr style="margin:20px 0;">
    """, unsafe_allow_html=True)

    # ── File Upload ──────────────────────────────────────────────────────────
    st.markdown("### 📂 Upload Documents")
    st.markdown(
        '<p style="color:#a1a1aa; font-size:0.85rem; margin-bottom:12px;">'
        'Files are indexed and explicitly stored in your project folder.</p>',
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        label="Choose files",
        type=ALLOWED_TYPES,
        accept_multiple_files=True,
        label_visibility="collapsed",
        key=f"file_uploader_{st.session_state.uploader_key}",
    )

    # Process newly uploaded files
    if uploaded_files:
        new_files = [
            f for f in uploaded_files
            if f.name not in st.session_state.processed_files
        ]
        if new_files:
            with st.spinner(f"🔄 Indexing {len(new_files)} file(s)…"):
                start_time = time.time()
                for uf in new_files:
                    try:
                        docs = load_documents_from_upload(uf)
                        if docs:
                            st.session_state.processed_files.append(uf.name)
                            build_or_update_vectorstore(docs)
                        else:
                            st.warning(f"⚠️ {uf.name} appears to be empty.")
                    except Exception as e:
                        st.error(f"❌ Failed to process **{uf.name}**: {e}")
                
                # Clearly indicate to the user the operation time and location
                elapsed = time.time() - start_time
                st.success(f"✅ Indexed in {elapsed:.1f}s. Saved entirely in `{FAISS_DB_DIR}`!")

    # Indexed document list
    if st.session_state.processed_files:
        st.markdown("**Local Data Store:**")
        for fname in st.session_state.processed_files:
            ext = fname.rsplit(".", 1)[-1].upper()
            badge_class = {
                "PDF":  "badge-pink",
                "DOCX": "badge-purple",
                "TXT":  "badge-cyan",
            }.get(ext, "badge-purple")
            st.markdown(
                f'<span class="badge {badge_class}">{ext}</span> '
                f'<span style="font-size:0.9rem; color:#f4f4f5; font-weight:500; margin-left:8px;">{fname}</span>',
                unsafe_allow_html=True,
            )
        st.markdown("")

    # ── Controls ─────────────────────────────────────────────────────────────
    st.markdown("<hr>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    with col2:
        if st.button("🚨 Clear DB", use_container_width=True):
            # Reset internal states
            st.session_state.vectorstore     = None
            st.session_state.processed_files = []
            
            # Incrementing key forces Streamlit to destroy and recreate the uploader empty,
            # preventing the old file from automatically re-indexing after clear.
            st.session_state.uploader_key   += 1
            
            # Force garbage collection to release Windows file locks on the FAISS index
            import gc
            gc.collect()
            time.sleep(0.1)
            
            if os.path.exists(FAISS_DB_DIR):
                shutil.rmtree(FAISS_DB_DIR, ignore_errors=True)
            st.rerun()

    # ── Model info ───────────────────────────────────────────────────────────
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        f'<div style="background: rgba(0,0,0,0.5); padding: 12px; border-radius: 8px; text-align: center;">'
        f'<p style="color:#a1a1aa; font-size:0.8rem; margin:0; font-weight: 500;">'
        f'Model: <span style="color:#67e8f9;">{MODEL_NAME}</span><br>'
        f'Embeddings: <span style="color:#c4b5fd;">{EMBEDDING_MODEL}</span></p>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Main header
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
st.markdown("""
<div style="text-align:center; padding: 40px 0 10px 0;">
    <h1 style="font-size:3.2rem; font-weight:800; margin:0;
               background: linear-gradient(90deg,#06b6d4 0%,#8b5cf6 100%);
               -webkit-background-clip:text; -webkit-text-fill-color:transparent;
               text-transform: uppercase;">
        Ask Your Documents
    </h1>
    <p style="color:#a1a1aa; margin-top:12px; font-size:1.1rem; font-weight: 500;">
        Fast semantic search across your files using local persistent vectors.
    </p>
</div>
<hr>
""", unsafe_allow_html=True)

# Active mode badge
if st.session_state.vectorstore:
    st.markdown(
        f'<div style="text-align:center; margin-bottom:24px;">'
        f'<span class="badge badge-cyan" style="font-size: 0.9rem; padding: 6px 16px;">'
        f'🚀 RAG MODE ACTIVATED — {len(st.session_state.processed_files)} DOC(S) IN DB</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div style="text-align:center; margin-bottom:24px;">'
        '<span class="badge badge-purple" style="font-size: 0.9rem; padding: 6px 16px;">'
        '💬 LLM MODE — UPLOAD DOCUMENTS TO ENABLE RAG</span>'
        '</div>',
        unsafe_allow_html=True,
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Chat history display
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # Show source citations for assistant messages (if any)
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📎 View Document Sources", expanded=False):
                seen = set()
                for doc in msg["sources"]:
                    src = doc.metadata.get("source", "Unknown")
                    page = doc.metadata.get("page")
                    label = f"{src}" + (f" — page {page + 1}" if page is not None else "")
                    if label not in seen:
                        seen.add(label)
                        st.markdown(
                            f'<span class="badge badge-purple" style="margin-top: 10px;">📄 {label}</span>',
                            unsafe_allow_html=True,
                        )
                    st.markdown(
                        f'<blockquote style="border-left:4px solid #06b6d4; '
                        f'padding-left:16px; margin-top: 10px; color:#d4d4d8; font-size:0.95rem; line-height: 1.6;">'
                        f'{doc.page_content[:280]}…</blockquote>',
                        unsafe_allow_html=True,
                    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Chat input & LLM invocation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
prompt_input = st.chat_input("Ask a question about your documents...")

if prompt_input:
    # ── Display user message ─────────────────────────────────────────────────
    with st.chat_message("user"):
        st.markdown(prompt_input)
    st.session_state.messages.append({
        "role":    "user",
        "content": prompt_input,
        "sources": [],
    })

    # ── Build LLM ────────────────────────────────────────────────────────────
    groq_api_key = os.environ.get("GROQ_API_KEY", "")
    if not groq_api_key:
        st.error("❌ GROQ_API_KEY is missing. Add it to your `.env` file.")
        st.stop()

    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name=MODEL_NAME,
        temperature=0.3,
        streaming=True,
    )

    # ── Generate response ────────────────────────────────────────────────────
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response        = ""
        source_docs          = []

        try:
            if st.session_state.vectorstore:
                # ── RAG path: stream chunks from retrieval chain ─────────────
                rag_chain = make_rag_chain(llm)
                with st.spinner("🔍 Contextualizing across vector index..."):
                    result = rag_chain.invoke({"input": prompt_input})

                full_response = result.get("answer", "")
                source_docs   = result.get("context", [])

                # Stream the response text character-by-character for effect
                streamed = ""
                for char in full_response:
                    streamed += char
                    response_placeholder.markdown(streamed + "▌")
                response_placeholder.markdown(full_response)

                # Source citations
                if source_docs:
                    with st.expander("📎 View Document Sources", expanded=False):
                        seen = set()
                        for doc in source_docs:
                            src   = doc.metadata.get("source", "Unknown")
                            page  = doc.metadata.get("page")
                            label = f"{src}" + (f" — page {page + 1}" if page is not None else "")
                            if label not in seen:
                                seen.add(label)
                                st.markdown(
                                    f'<span class="badge badge-purple" style="margin-top: 10px;">📄 {label}</span>',
                                    unsafe_allow_html=True,
                                )
                            st.markdown(
                                f'<blockquote style="border-left:4px solid #06b6d4; '
                                f'padding-left:16px; margin-top: 10px; color:#d4d4d8; font-size:0.95rem; line-height: 1.6;">'
                                f'{doc.page_content[:280]}…</blockquote>',
                                unsafe_allow_html=True,
                            )

            else:
                # ── Fallback: plain LLM, true streaming ──────────────────────
                chain = make_llm_chain(llm)
                for chunk in chain.stream({"input": prompt_input}):
                    full_response += chunk
                    response_placeholder.markdown(full_response + "▌")
                response_placeholder.markdown(full_response)

        except Exception as e:
            full_response = f"⚠️ An error occurred: {e}"
            response_placeholder.error(full_response)

    # ── Persist assistant message ────────────────────────────────────────────
    st.session_state.messages.append({
        "role":    "assistant",
        "content": full_response,
        "sources": source_docs,
    })
