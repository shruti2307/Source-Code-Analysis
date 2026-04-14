from langchain_community.vectorstores import Chroma
from src.helper import load_embedding, repo_ingestion
import subprocess

from dotenv import load_dotenv
import os

from flask import Flask, render_template, jsonify, request

from langchain_openai import ChatOpenAI

# ✅ NEW IMPORTS (latest langchain)
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate

app = Flask(__name__)



load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("❌ OPENAI_API_KEY not found in environment")

# Load embeddings + DB
embeddings = load_embedding()
persist_directory = "db"

vectordb = Chroma(
    persist_directory=persist_directory,
    embedding_function=embeddings
)

# LLM
llm = ChatOpenAI(model="gpt-3.5-turbo")

# ✅ NEW CHAIN (replaces ConversationalRetrievalChain)
retriever = vectordb.as_retriever(search_type="mmr", search_kwargs={"k": 8})

prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the provided context.

<context>
{context}
</context>

Question: {input}
""")

document_chain = create_stuff_documents_chain(llm, prompt)

qa = create_retrieval_chain(retriever, document_chain)


@app.route('/', methods=["GET", "POST"])
def index():
    return render_template('index.html')


@app.route('/chatbot', methods=["POST"])
def gitRepo():
    repo_url = request.form['question']

    repo_ingestion(repo_url)

    # run indexing safely
    subprocess.run(["python", "store_index.py"], check=True)

    return jsonify({"response": "Repo indexed successfully"})

@app.route("/get", methods=["GET", "POST"])
def chat():
    msg = request.form["msg"]
    user_input = msg

    print(user_input)

    if user_input == "clear":
        if os.path.exists("repo"):
            import shutil
            shutil.rmtree("repo")

    # ✅ NEW invocation
    result = qa.invoke({"input": user_input})

    print(result["answer"])
    return result["answer"]


if __name__ == '__main__':
    app.run(host="0.0.0.0", port=8080, debug=True, use_reloader=False)