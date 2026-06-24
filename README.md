# PDF Q&A with RAG

Ask questions about any PDF and get accurate answers — powered by Retrieval-Augmented Generation (RAG), LangChain, and Groq.

## What it does

Drop in any PDF. Ask it anything. It finds the most relevant sections and answers from the document — without hallucinating facts that aren't there.

**Example (tested on Atomic Habits by James Clear):**
```
Ask a question: What are the four laws of behavior change?

Answer: The four laws of behavior change are:
1. Make it obvious
2. Make it attractive
3. Make it easy
4. Make it satisfying
```

If the answer isn't in the document, it says so — it never makes things up.

## Tech stack

- Python
- Groq API (Llama 3.3 70B)
- LangChain + LangChain Community
- ChromaDB (vector store)
- Sentence Transformers (`all-MiniLM-L6-v2`) for embeddings
- PyPDF

## How RAG works

```
1. LOAD   → Read the PDF page by page
2. CHUNK  → Split into 500-character overlapping chunks
3. EMBED  → Convert each chunk into a vector using a sentence transformer
4. SEARCH → On each question, find the 3 most relevant chunks
5. ANSWER → Send those chunks + question to the LLM to answer from
```

The LLM never reads the whole document — only the relevant parts. This keeps responses accurate and fast.

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/balaji1001-sketch/pdf-qa-rag
cd pdf-qa-rag
```

**2. Create a virtual environment**
```bash
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux
```

**3. Install dependencies**
```bash
pip install langchain langchain-community langchain-text-splitters chromadb sentence-transformers pypdf groq
```

**4. Add your PDF**

Place your PDF in the project folder and update this line in `rag.py`:
```python
loader = PyPDFLoader("your_file.pdf")
```

**5. Set your Groq API key**
```bash
set GROQ_API_KEY=your_key_here  # Windows
export GROQ_API_KEY=your_key_here  # Mac/Linux
```

**6. Run**
```bash
python rag.py
```

The first run takes ~1 minute to embed the document. After that, answers are instant.

## Features

- Works with any PDF — books, reports, manuals, contracts
- Honest — says "I could not find that" instead of hallucinating
- Local embeddings — no extra API key needed for the vector search
- Runs in a loop — ask multiple questions in one session

## Get a free Groq API key

[console.groq.com](https://console.groq.com)
