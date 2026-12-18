import os
import time
import hashlib

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore

from src.helper import (
    load_pdf_file,
    text_split,
    download_hugging_face_embeddings
)

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

if not PINECONE_API_KEY:
    raise ValueError("Pinecone API key is missing")

pc = Pinecone(api_key=PINECONE_API_KEY)

index_name = "medicalbot"

# Create index only if it does not exist
if not pc.has_index(index_name):
    print("Creating Pinecone index...")

    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )
else:
    print("Pinecone index already exists")

# Wait until the index is ready
for _ in range(60):
    index_info = pc.describe_index(index_name)

    if index_info.status["ready"]:
        break

    time.sleep(2)
else:
    raise TimeoutError("Pinecone index is not ready")

if index_info.dimension != 384:
    raise ValueError("Pinecone index dimension must be 384")

# Load medical PDF
print("Loading PDF documents...")
extracted_data = load_pdf_file(data="Data/")

# Split documents into chunks
text_chunks = text_split(extracted_data)
print(f"Total chunks: {len(text_chunks)}")

# Load embedding model
print("Loading embedding model...")
embeddings = download_hugging_face_embeddings()

# Generate consistent IDs to prevent duplicates
ids = [
    hashlib.sha256(
        f"{i}:{chunk.page_content}".encode("utf-8")
    ).hexdigest()
    for i, chunk in enumerate(text_chunks)
]

# Store embeddings in Pinecone
print("Uploading embeddings to Pinecone...")

docsearch = PineconeVectorStore.from_documents(
    documents=text_chunks,
    embedding=embeddings,
    index_name=index_name,
    ids=ids
)

print("Medical document indexing completed successfully!")