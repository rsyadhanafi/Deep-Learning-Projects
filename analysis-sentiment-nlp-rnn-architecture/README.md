# ✦ arXiv Pulse: Research Sentiment & Architecture Analyzer

An end-to-end Deep Learning & Natural Language Processing (NLP) pipeline designed to scrape, analyze, and classify scientific research abstracts from the **arXiv API**—specifically comparing architectural trends and sentiments between **Recurrent Neural Networks (RNN)** and **Transformers**.

![arXiv Pulse Dashboard Preview](assets/dashboard-pulse-preview.png)

## Key Highlights
- **Automated XML Data Ingestion:** Real-time abstract scraping directly from the official arXiv API.
- **LSTM Sequence Modeling:** Custom bidirectional/stacked LSTM network trained on tokenized scientific corpora, achieving **96.67% Validation Accuracy**.
- **Interactive Bento Inference UI:** Embedded `ipywidgets` + HTML/SVG dashboard inside Google Colab for zero-setup, real-time abstract sentiment inference.

## Tech Stack
- **Deep Learning & NLP:** Python, TensorFlow / Keras (LSTM), NLTK, Scikit-learn
- **Data Engineering:** arXiv XML API, Pandas, NumPy
- **Interactive UI:** IPyWidgets, Custom HTML/CSS/SVG Bento Dashboard

## Repository Structure
- `notebooks/arxiv_lstm_sentiment_pulse.ipynb` — Complete pipeline from API scraping and text preprocessing to model training and the interactive *arXiv Pulse* dashboard.
- `data/` — Processed arXiv abstract corpus.
- `models/` — Exported `.keras` model weights and `tokenizer.pkl` for inference.
- `assets/` — Dashboard preview and training evaluation plots.

## Quickstart (Google Colab)
1. Open `notebooks/arxiv_lstm_sentiment_pulse.ipynb` in Google Colab.
2. Run all cells sequentially to scrape fresh abstracts, train the LSTM model, and launch the **arXiv Pulse** interactive widget at the bottom of the notebook.