import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from wordcloud import WordCloud

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.predict import predict_all, predict_batch

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

st.set_page_config(page_title="Sentiment Analysis", layout="wide")
st.title("Sentiment Analysis Dashboard")

tab1, tab2, tab3 = st.tabs(["Single Text Analysis", "CSV Upload", "Model Performance"])

# ─── Tab 1: Single Text Analysis ───────────────────────────────────────────────
with tab1:
    st.write("Enter text below to analyze its sentiment using Naive Bayes, Logistic Regression, and LSTM models.")
    text = st.text_area("Enter text to analyze:", height=150, placeholder="Type or paste text here...")

    if st.button("Analyze Sentiment", type="primary"):
        if not text.strip():
            st.warning("Please enter some text.")
        else:
            with st.spinner("Analyzing..."):
                results = predict_all(text)

            scores = {
                "Positive": results["positive"],
                "Negative": results["negative"],
                "Neutral": results["neutral"],
            }
            top = max(scores, key=scores.get)
            st.subheader(f"Overall Sentiment: {top}")

            col1, col2, col3 = st.columns(3)
            col1.metric("Positive", f"{scores['Positive']:.1f}%")
            col2.metric("Negative", f"{scores['Negative']:.1f}%")
            col3.metric("Neutral", f"{scores['Neutral']:.1f}%")

            st.subheader("Sentiment Distribution")
            chart_df = pd.DataFrame({
                "Sentiment": list(scores.keys()),
                "Percentage": list(scores.values()),
            })
            st.bar_chart(chart_df.set_index("Sentiment"))

            st.subheader("Per-Model Results")
            for name, r in results["models"].items():
                display_name = name.replace("_", " ").title()
                st.write(f"**{display_name}**: {r['label']} — "
                         f"Positive: {r['positive']:.3f}, Negative: {r['negative']:.3f}")

            # Word cloud of input text
            st.subheader("Word Cloud")
            if text.strip():
                wc = WordCloud(width=800, height=400, background_color="white").generate(text)
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.imshow(wc, interpolation="bilinear")
                ax.axis("off")
                st.pyplot(fig)
                plt.close(fig)

# ─── Tab 2: CSV Upload ─────────────────────────────────────────────────────────
with tab2:
    st.write("Upload a CSV file with a `text` column to get batch predictions.")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        if "text" not in df.columns:
            st.error("CSV must contain a `text` column.")
        else:
            st.write(f"Loaded {len(df)} rows. Previewing first 5:")
            st.dataframe(df.head())

            if st.button("Run Batch Prediction", type="primary"):
                with st.spinner(f"Analyzing {len(df)} texts..."):
                    results_df = predict_batch(df["text"].astype(str).tolist())

                st.subheader("Prediction Results")
                st.dataframe(results_df)

                csv_data = results_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Results as CSV",
                    csv_data,
                    "sentiment_results.csv",
                    "text/csv",
                )

                # Word cloud of all reviews
                st.subheader("Word Cloud — All Reviews")
                all_text = " ".join(df["text"].astype(str).tolist())
                if all_text.strip():
                    wc = WordCloud(width=800, height=400, background_color="white").generate(all_text)
                    fig, ax = plt.subplots(figsize=(10, 5))
                    ax.imshow(wc, interpolation="bilinear")
                    ax.axis("off")
                    st.pyplot(fig)
                    plt.close(fig)

# ─── Tab 3: Model Performance ──────────────────────────────────────────────────
with tab3:
    metrics_path = os.path.join(MODELS_DIR, "metrics.json")
    if not os.path.exists(metrics_path):
        st.warning("No metrics found. Run `python -m src.train_models` first to generate `models/metrics.json`.")
    else:
        with open(metrics_path) as f:
            metrics = json.load(f)

        # Accuracy metrics
        st.subheader("Model Accuracy")
        acc_data = {name.replace("_", " ").title(): m["accuracy"] for name, m in metrics.items()}
        col1, col2, col3 = st.columns(3)
        cols = [col1, col2, col3]
        for i, (name, acc) in enumerate(acc_data.items()):
            cols[i].metric(name, f"{acc:.4f}")

        # Comparison bar chart
        st.subheader("Accuracy Comparison")
        acc_df = pd.DataFrame({
            "Model": list(acc_data.keys()),
            "Accuracy": list(acc_data.values()),
        })
        st.bar_chart(acc_df.set_index("Model"))

        # Confusion matrix heatmaps
        st.subheader("Confusion Matrices")
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, (name, m) in zip(axes, metrics.items()):
            cm = np.array(m["confusion_matrix"])
            im = ax.imshow(cm, cmap="Blues")
            ax.set_title(name.replace("_", " ").title())
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Neg", "Pos"])
            ax.set_yticklabels(["Neg", "Pos"])
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black")
            fig.colorbar(im, ax=ax, fraction=0.046)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
