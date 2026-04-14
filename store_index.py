from src.helper import load_repo, text_splitter, load_embedding
from langchain_community.vectorstores import Chroma
import os

repo_path = "repo"
db_path = "db"

print("📦 Loading repo...")
documents = load_repo(repo_path)

print("✂️ Splitting documents...")
chunks = text_splitter(documents)

print("🔌 Loading embeddings model...")
embeddings = load_embedding()

# SAFETY CHECK
if len(chunks) == 0:
    raise ValueError("No chunks generated")

print("📦 Creating vector DB... (this may take time)")

vectordb = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=db_path
)

vectordb.persist()

print("✅ Vector DB created successfully")