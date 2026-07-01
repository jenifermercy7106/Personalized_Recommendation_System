"""
Day 3 — Streamlit UI for CNN Product Image Classifier
Run with: python -m streamlit run app/streamlit_ui.py
(from inside day3_dl_cnn_fastapi/)
"""

import streamlit as st
import requests
from PIL import Image
import io
import matplotlib.pyplot as plt
import numpy as np

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Product Image Classifier",
    page_icon="🛍️",
    layout="centered"
)

FASTAPI_URL = "http://localhost:8000/predict"

CATEGORY_EMOJI = {
    "Beauty":      "💄",
    "Electronics": "💻",
    "Fashion":     "👗",
    "Grocery":     "🛒",
    "Home":        "🏠",
    "Sports":      "⚽",
}

# ── Header ───────────────────────────────────────────────────
st.title("🛍️ Product Image Classifier")
st.markdown("**Day 3 Deliverable — CNN + Transfer Learning + FastAPI**")
st.markdown("Upload a product image and the CNN model will predict its category.")
st.divider()

# ── Upload ───────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload a product image",
    type=["jpg", "jpeg", "png", "webp"],
    help="Supported formats: JPG, PNG, WEBP"
)

if uploaded_file:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📸 Uploaded Image")
        image = Image.open(uploaded_file)
        st.image(image, use_column_width=True)
        st.caption(f"Size: {image.size[0]}×{image.size[1]} px")

    # ── Call FastAPI ─────────────────────────────────────────
    with st.spinner("Classifying image..."):
        try:
            uploaded_file.seek(0)
            response = requests.post(
                FASTAPI_URL,
                files={"file": (uploaded_file.name, uploaded_file.getvalue(), "image/jpeg")}
            )

            if response.status_code == 200:
                result = response.json()
                predicted  = result["predicted_category"]
                confidence = result["confidence"]
                all_probs  = result["all_probabilities"]

                with col2:
                    st.subheader("🎯 Prediction Result")
                    emoji = CATEGORY_EMOJI.get(predicted, "📦")

                    # Big result card
                    st.markdown(
                        f"""
                        <div style='background:#1F3864; padding:20px; border-radius:12px; text-align:center;'>
                            <div style='font-size:48px'>{emoji}</div>
                            <div style='color:white; font-size:28px; font-weight:bold'>{predicted}</div>
                            <div style='color:#00B0F0; font-size:20px'>{confidence*100:.1f}% confidence</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.markdown("")

                    # Confidence level indicator
                    if confidence >= 0.80:
                        st.success("✅ High confidence prediction")
                    elif confidence >= 0.50:
                        st.warning("⚠️ Moderate confidence prediction")
                    else:
                        st.error("❌ Low confidence — try a clearer image")

                # ── Probability Chart ─────────────────────────────
                st.divider()
                st.subheader("📊 All Category Probabilities")

                categories = list(all_probs.keys())
                probs      = [all_probs[c] * 100 for c in categories]
                colors     = ["#1F3864" if c == predicted else "#D6E4F7" for c in categories]

                fig, ax = plt.subplots(figsize=(8, 3.5))
                bars = ax.barh(categories, probs, color=colors)
                ax.set_xlabel("Confidence (%)")
                ax.set_title("Prediction Confidence per Category")
                ax.set_xlim(0, 105)

                # Add value labels on bars
                for bar, prob in zip(bars, probs):
                    ax.text(
                        bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                        f"{prob:.1f}%", va="center", fontsize=9
                    )

                plt.tight_layout()
                st.pyplot(fig)

                # ── Raw JSON ──────────────────────────────────────
                with st.expander("🔍 View Raw API Response (JSON)"):
                    st.json(result)

            else:
                st.error(f"API Error {response.status_code}: {response.text}")

        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot connect to FastAPI server!")
            st.info("Make sure FastAPI is running:\n```\nuvicorn app.main:app --reload\n```")

else:
    # ── Instructions when no image uploaded ──────────────────
    st.info("👆 Upload a product image above to get started")

    st.subheader("📦 Supported Categories")
    cols = st.columns(3)
    for i, (cat, emoji) in enumerate(CATEGORY_EMOJI.items()):
        with cols[i % 3]:
            st.markdown(f"### {emoji} {cat}")

    st.divider()
    st.subheader("🏗️ Model Architecture")
    st.markdown("""
    | Component | Details |
    |---|---|
    | **Model 1** | SimpleCNN (trained from scratch) |
    | **Model 2** | ResNet18 (Transfer Learning) |
    | **Best Model** | SimpleCNN — val_acc = **100%** |
    | **Input Size** | 64 × 64 pixels |
    | **Categories** | 6 product categories |
    | **Deployment** | FastAPI REST API |
    """)
