import os
import shutil
from git import Repo

from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers import LanguageParser

from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings


# ----------------------------
# SAFE CLONE
# ----------------------------
def repo_ingestion(repo_url):
    repo_path = "repo"

    if os.path.exists(repo_path):
        shutil.rmtree(repo_path, ignore_errors=True)

    print("🔽 Cloning repo...")
    Repo.clone_from(repo_url, to_path=repo_path)
    print("✅ Repo cloned")

    return repo_path


# ----------------------------
# LOAD FILES SAFELY
# ----------------------------
def load_repo(repo_path):
    loader = GenericLoader.from_filesystem(
        repo_path,
        glob="**/*",
        suffixes=[".py"],
        parser=LanguageParser(
            language=Language.PYTHON,
            parser_threshold=0
        )
    )

    documents = loader.load()

    print(f"📄 Total documents loaded: {len(documents)}")

    if not documents:
        raise ValueError("No documents found in repo")

    return documents


# ----------------------------
# SAFE CHUNKING
# ----------------------------
def text_splitter(documents):
    splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON,
        chunk_size=300,
        chunk_overlap=30
    )

    chunks = splitter.split_documents(documents)

    print(f"🧩 Total chunks created: {len(chunks)}")

    # LIMIT FOR SAFETY (important for production)
    chunks = chunks[:100]

    return chunks


# ----------------------------
# EMBEDDINGS (SAFE INIT)
# ----------------------------
def load_embedding():
    return OpenAIEmbeddings(
        model="text-embedding-3-small"  # cheaper + faster + safer
    )