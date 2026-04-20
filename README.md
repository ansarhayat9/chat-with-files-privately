# 🤖 Nexus RAG Chatbot

CHAT WITH PRIVATE FILES

A production-ready Retrieval-Augmented Generation (RAG) chatbot built with **Streamlit**, **LangChain**, **FAISS**, and **Groq** (Llama 3.1).

Upload your documents and chat with them — or just ask general questions without any files.

---

## ✨ Features

| Feature | Details |
|---------|---------|
| 📂 **Multi-format File Upload** | Upload PDF, DOCX, or TXT files (multiple at once) |
| 💽 **Local Persistent DB** | Upload once. Files are physically hashed and permanently retained locally until you click "Clear DB" |
| ⚡ **Streaming Responses** | Real-time streamed output from Groq's Llama 3.1 |
| 📎 **Source Citations** | Every answer highlights which document chunks were used |
| 💬 **LLM Mode** | Works natively without documents using raw LLM knowledge |
| 🎨 **Cyberpunk UI Theme** | Custom Ultra-Dark mode explicitly enforcing visibility and contrasting UI components |

---

## 🗂 Project Structure
Below is an overview of the key files. Note that `.env` and `faiss_local_db/` are explicitly blocked from Git via `.gitignore`.

```
Chatbot-with-RAG/
├── app.py                      # Main Chatbot application ⭐ (formerly phase_3.py)
├── requirements.txt            # All necessary dependencies
├── .env.example                # Template for environment variables (To be pushed)
├── .env                        # Your actual API keys (DO NOT PUSH)
├── .gitignore                  # Prevents secrets/large files being sent to Github
├── .streamlit/
│   └── config.toml             # Forces Streamlit rendering to Cyberpunk Dark Theme
├── NEXUS_System_Architecture.txt # Sample context file for testing
├── faiss_local_db/             # Auto-generated. Stores document embeddings (DO NOT PUSH)
└── README.md
```

---

<img width="1359" height="608" alt="chat2" src="https://github.com/user-attachments/assets/3c643461-c1f3-474a-a65e-3aebdd70e4da" />
<img width="1364" height="630" alt="chat1" src="https://github.com/user-attachments/assets/7f689f89-2336-46b0-a098-8e9cce30ef68" />


## 🚀 Quick Start

### 1. Clone & navigate

```bash
git clone <your-repo-url>
cd Chatbot-with-RAG-main
```

### 2. Create virtual environment

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> ⚠️ **Note:** PyTorch (~115 MB) and sentence-transformers are large packages. The first installation will take a few minutes.

### 4. Set up API keys

Copy `.env.example` to `.env` and insert your keys directly into the new `.env` file:

```bash
cp .env.example .env
```

```env
GROQ_API_KEY=your_groq_api_key_here
HF_TOKEN=your_huggingface_token_here   # optional, for gated models
```

Get a free Groq API key at: https://console.groq.com/

### 5. Run the app

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

---

## 🧠 Architecture Overview

```
User uploads file
      ↓
Document parsed (PDF / DOCX / TXT)
      ↓
Text split into chunks (1000 chars, 150 overlap)
      ↓
Chunks embedded using all-MiniLM-L6-v2
      ↓
Embeddings persistently stored in ./faiss_local_db
      ↓
User asks a question
      ↓
Top 4 relevant chunks retrieved instantly from FAISS
      ↓
Chunks + question sent to Groq (Llama 3.1)
      ↓
Answer streamed back incrementally with citations
```

---


