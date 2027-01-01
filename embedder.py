import os

from sentence_transformers import SentenceTransformer  # type: ignore

model = SentenceTransformer('all-MiniLM-L6-v2')

def embed_texts(texts):
    return model.encode(texts)

if __name__ == "__main__":
    # Only needed when running this file directly, not by the API
    from loader import load_all_documents
    from chunker import chunk_documents

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DOCS_DIR = os.path.join(BASE_DIR, "docs")

    docs = load_all_documents(DOCS_DIR)
    chunks = chunk_documents(docs)

    texts = [chunk["text"] for chunk in chunks]
    vectors = embed_texts(texts)

    print("Shape of vectors:", vectors.shape)
    print("First 5 numbers of chunk 0:", vectors[0][:5])

