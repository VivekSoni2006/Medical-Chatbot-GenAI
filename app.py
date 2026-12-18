import os

from flask import Flask, render_template, request, Response
from dotenv import load_dotenv

from src.helper import download_hugging_face_embeddings
from src.prompt import system_prompt

from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain
)
from langchain_core.prompts import ChatPromptTemplate


app = Flask(__name__)

# Load environment variables
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

# Validate API keys
if not PINECONE_API_KEY:
    raise ValueError("Pinecone API key is missing")

if not GOOGLE_API_KEY:
    raise ValueError("Google API key is missing")


# Load embedding model
print("Loading embedding model...")
embeddings = download_hugging_face_embeddings()

# Connect to existing Pinecone index
print("Connecting to Pinecone...")

docsearch = PineconeVectorStore.from_existing_index(
    index_name="medicalbot",
    embedding=embeddings
)

# Configure similarity-based retrieval
retriever = docsearch.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# Initialize Gemini
print("Initializing Gemini...")

llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    max_retries=2
)

# Create prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])

# Create question-answering chain
question_answer_chain = create_stuff_documents_chain(
    llm,
    prompt
)

# Create complete RAG pipeline
rag_chain = create_retrieval_chain(
    retriever,
    question_answer_chain
)

print("RAG pipeline initialized successfully!")


# Render chatbot interface
@app.route("/")
def index():
    return render_template("chat.html")


# Process user questions
@app.route("/get", methods=["POST"])
def chat():

    msg = request.form.get("msg", "").strip()

    if not msg:
        return "Please enter a valid question.", 400

    if len(msg) > 2000:
        return "Your question is too long.", 400

    try:
        response = rag_chain.invoke({"input": msg})

        return Response(
            response["answer"],
            mimetype="text/plain"
        )

    except Exception as e:
        app.logger.error(
            "RAG request failed: %s", type(e).__name__
        )

        return "Unable to generate a response. Please try again.", 500


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=int(os.getenv("PORT", "8080")),
        debug=False
    )