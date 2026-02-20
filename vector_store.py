import os
import pandas as pd
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# Configuration
DB_DIR = "chroma_db"
CSV_FILE = "data/clean_products.csv"

os.makedirs(DB_DIR, exist_ok=True)

print("Loading clean products...")
df = pd.read_csv(CSV_FILE)

print("Initializing embeddings...")
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

vector_store = Chroma(
    collection_name="products",
    persist_directory=DB_DIR,
    embedding_function=embeddings
)

existing_count = vector_store._collection.count()
print("Existing documents in DB:", existing_count)

if existing_count == 0:
    print("Creating embeddings for products...")

    documents = []
    ids = []

    for i, row in df.iterrows():
        content = f"""
        Product Name: {row['name']}
        Brand: {row['brand']}
        Category: {row['categories']}
        Price: {row['price']}
        Average Rating: {row['avg_rating']}
        Summary: {row['summary']}
        """

        doc = Document(
            page_content=content,
            metadata={
                "price": row["price"],
                "rating": row["avg_rating"],
                "category": row["categories"]
            }
        )

        documents.append(doc)
        ids.append(str(i))

    vector_store.add_documents(documents=documents, ids=ids)
    print("✅ Embeddings created successfully.")

else:
    print("Using existing embeddings.")

retriever = vector_store.as_retriever(search_kwargs={"k": 5})

print("Retriever ready ✅")

