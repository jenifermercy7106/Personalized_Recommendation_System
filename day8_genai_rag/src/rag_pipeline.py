"""
rag_pipeline.py
----------------
Day 8 Deliverable: RAG pipeline for a product Q&A assistant.

Retrieval: TF-IDF cosine similarity over product+review text chunks —
this runs fully offline and is a legitimate (if simpler) retrieval
mechanism. For production, swap in `sentence-transformers` embeddings +
a real vector DB (FAISS/Chroma/Pinecone); code for that path is included
below as `build_embedding_index()` but requires internet to download the
embedding model.

Generation: prompt-templated context-grounded answer. Without an LLM API
key configured, this returns the retrieved context directly (extractive
answer) rather than fabricating a generative call — swap in your LLM of
choice in `generate_answer()`.
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ProductRAG:
    def __init__(self, products: pd.DataFrame, reviews: pd.DataFrame = None):
        self.products = products.reset_index(drop=True)
        docs = self.products.apply(
            lambda r: f"{r['product_name']} ({r['category']} > {r['sub_category']}) by {r['brand']}, "
                      f"priced ${r['price']:.2f}, rated {r['avg_rating']}/5.",
            axis=1,
        ).tolist()
        self.doc_ids = self.products["product_id"].tolist()
        self.doc_sources = ["product"] * len(docs)

        if reviews is not None and len(reviews) > 0:
            review_docs = reviews.apply(lambda r: f"Review for product {r['product_id']}: {r['review_text']}", axis=1).tolist()
            docs += review_docs
            self.doc_ids += reviews["product_id"].tolist()
            self.doc_sources += ["review"] * len(review_docs)

        self.docs = docs
        self.vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
        self.doc_matrix = self.vectorizer.fit_transform(self.docs)

    def retrieve(self, query, top_k=5):
        query_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self.doc_matrix)[0]
        top_idx = np.argsort(sims)[::-1][:top_k]
        results = [
            {"doc": self.docs[i], "product_id": self.doc_ids[i], "source": self.doc_sources[i], "score": float(sims[i])}
            for i in top_idx if sims[i] > 0
        ]
        return results

    def build_prompt(self, query, retrieved):
        context = "\n".join(f"- {r['doc']}" for r in retrieved)
        prompt = (
            "You are a helpful shopping assistant. Answer the customer's question using ONLY "
            "the context below. If the context doesn't contain the answer, say you don't have "
            "that information.\n\n"
            f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
        )
        return prompt

    def generate_answer(self, query, top_k=5, llm_call=None):
        """
        llm_call: optional function(prompt: str) -> str, e.g. wrapping an
        Anthropic/OpenAI API call. If not provided, returns an extractive
        answer built directly from the top retrieved context (fully offline).
        """
        retrieved = self.retrieve(query, top_k=top_k)
        prompt = self.build_prompt(query, retrieved)
        if llm_call is not None:
            answer = llm_call(prompt)
        else:
            if retrieved:
                answer = "Based on our catalog: " + " ".join(r["doc"] for r in retrieved[:3])
            else:
                answer = "I don't have information matching that question in the product catalog."
        return answer, retrieved


def build_embedding_index(products: pd.DataFrame):
    """
    Production-grade alternative retrieval using sentence-transformers +
    a real vector DB. Requires internet access to download the embedding
    model the first time. Not used by default in this offline build.
    """
    from sentence_transformers import SentenceTransformer
    import chromadb

    model = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.Client()
    collection = client.create_collection("products")

    docs = products.apply(lambda r: f"{r['product_name']} {r['category']} {r['brand']}", axis=1).tolist()
    embeddings = model.encode(docs).tolist()
    collection.add(
        documents=docs, embeddings=embeddings,
        ids=[str(pid) for pid in products["product_id"]],
    )
    return collection, model
