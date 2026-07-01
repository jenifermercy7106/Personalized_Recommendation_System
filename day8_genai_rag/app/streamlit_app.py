"""
Day 8 Deliverable: Streamlit UI for the Product Q&A RAG assistant.
Run: streamlit run app/streamlit_app.py
"""
import streamlit as st
import pandas as pd
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rag_pipeline import ProductRAG

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(page_title="Product Assistant — Day 8 RAG", layout="centered")
st.title("🛍️ Real Estate → Retail Assistant (RAG)")
st.caption("Day 8 — RAG, Vector Databases & Prompt Engineering")

@st.cache_resource
def load_rag():
    products = pd.read_csv(os.path.join(BASE, "..", "data", "raw", "products.csv"))
    reviews_path = os.path.join(BASE, "..", "data", "reviews", "customer_reviews.csv")
    reviews = pd.read_csv(reviews_path) if os.path.exists(reviews_path) else None
    return ProductRAG(products, reviews)

rag = load_rag()

query = st.text_input("Ask about a product:", "Do you have a good budget bluetooth speaker?")
top_k = st.slider("Number of context chunks to retrieve", 1, 10, 5)

if st.button("Ask"):
    answer, retrieved = rag.generate_answer(query, top_k=top_k)
    st.subheader("Answer")
    st.write(answer)
    st.subheader("Retrieved context")
    for r in retrieved:
        st.write(f"**[{r['source']}]** (score={r['score']:.3f}) {r['doc']}")
