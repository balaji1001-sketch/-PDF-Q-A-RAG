import os
from groq import Groq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings

# ─── 1. LOAD ───────────────────────────────────────────────
print("Loading PDF...")
loader = PyPDFLoader("atomic_habits.pdf")  # put your PDF in the same folder
docs = loader.load()
print(f"Loaded {len(docs)} pages")

# ─── 2. CHUNK ──────────────────────────────────────────────
print("Splitting into chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(docs)
print(f"Created {len(chunks)} chunks")

# ─── 3. EMBED + STORE ──────────────────────────────────────
print("Embedding chunks... (first time takes ~1 min)")
embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(chunks, embeddings)
print("Done. Ready to answer questions.\n")

# ─── 4. SEARCH + ANSWER ────────────────────────────────────
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

while True:
    question = input("Ask a question: ")

    if question.lower() in ["exit", "quit"]:
        break

    # find the 3 most relevant chunks
    results = vectorstore.similarity_search(question, k=3)
    context = "\n\n".join([r.page_content for r in results])

    # send context + question to LLM
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": "Answer the question using only the context provided. If the answer is not in the context, say 'I could not find that in the document.'"
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}"
            }
        ]
    )

    print(f"\nAnswer: {response.choices[0].message.content}\n")
    print("-" * 50)