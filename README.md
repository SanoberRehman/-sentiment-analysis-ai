# Sentiment Analysis Project

Multi-model sentiment analysis using Naive Bayes, Logistic Regression, and LSTM on the IMDB dataset. Includes a Streamlit dashboard with word clouds, confusion matrices, model comparison, and CSV batch prediction.

## Setup

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Train Models

Using the IMDB dataset (default):

```bash
python -m src.train_models
```

Using a custom CSV (must have `text` and `label` columns):

```bash
python -m src.train_models path/to/dataset.csv
```

Trained models and metrics are saved to the `models/` folder.

## Predict from CLI

```bash
python -m src.predict "This movie was absolutely fantastic!"
```

## Launch Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard has three tabs:
- **Single Text Analysis** — enter text, view sentiment scores, per-model breakdown, and word cloud
- **CSV Upload** — upload a CSV with a `text` column for batch prediction, download results, and view word cloud
- **Model Performance** — accuracy comparison, confusion matrix heatmaps (requires training first)

## Project Structure

```
src/
  preprocessing.py   - Text cleaning, IMDB/CSV loading
  features.py        - TF-IDF vectorization
  train_models.py    - Train NB, LR, and LSTM; save metrics
  lstm_model.py      - LSTM model definition and training
  predict.py         - Load models and predict sentiment (single + batch)
dashboard/
  app.py             - Streamlit dashboard with tabs
models/              - Saved models and metrics (generated after training)
data/                - Dataset directory
requirements.txt     - Python dependencies
```
