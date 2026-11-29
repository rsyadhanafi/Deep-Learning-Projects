# ⚡ SentiPulse AI — IMDB 50K Movie Review Sentiment Analysis

[![Live Demo](https://img.shields.io/badge/Live_Demo-GitHub_Pages-2563EB?style=for-the-badge&logo=github)](https://rsyadhanafi.github.io/imdb-sentiment-analysis/)
[![Python](https://img.shields.io/badge/Python-3.10+-111827?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow_/_Keras-LSTM-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Gensim](https://img.shields.io/badge/Gensim-Word2Vec-10B981?style=for-the-badge)](https://radimrehurek.com/gensim/)

An end-to-end **Natural Language Processing (NLP) & Deep Learning** project that classifies sentiment polarity on **50,000 IMDB movie reviews** using **LSTM (Long Short-Term Memory)** networks, paired with an interactive web dashboard for real-time inference inspection.

🔗 **Interactive Dashboard Demo:** [https://rsyadhanafi.github.io/imdb-sentiment-analysis/](https://rsyadhanafi.github.io/imdb-sentiment-analysis/)

---

## 📊 Experimental Results & Model Comparison

This study evaluates how word representation strategies affect sequential neural network convergence on sentiment classification:

| Model Architecture | Embedding Strategy | Weight Status | Stopping Epoch | Peak Val Accuracy |
| :--- | :--- | :--- | :---: | :---: |
| **Model 1 (Baseline)** | Pre-trained Gensim Word2Vec | `trainable=False` (Frozen) | Epoch 3 (`EarlyStopping`) | **51.20%** |
| **Model 2 (Proposed)** | End-to-End Keras Embedding | `trainable=True` (Fine-tuned) | Epoch 9 | **86.39% (`+35.19%`)** |

### Key Engineering Takeaway
> In sentiment-sensitive tasks, static unsupervised embeddings (`Word2Vec`) often place antonyms such as *"masterpiece"* and *"terrible"* close together in vector space because they share similar syntactic contexts. Unfreezing the embedding layer (`trainable=True`) allows backpropagation gradients to reorganize the embedding space specifically around sentiment polarity.

---

## 🛠️ Data & NLP Pipeline

1. **Data Hygiene & Stratified Splitting:**
   * Audited **50,000 raw reviews** and removed **418 exact duplicates** to eliminate train-validation leakage, leaving **49,582 unique reviews** (`24,884` Positive / `24,698` Negative).
   * Split into **80% Train** (`39,665`), **10% Validation** (`4,958`), and **10% Test** (`4,959`).
2. **Text Normalization:**
   * Case folding, HTML tag stripping (`<br />`), URL removal, and regex punctuation filtering.
   * **NLTK** English stopword filtering and **WordNet Lemmatization**.
3. **Tokenization & Sequence Padding:**
   * Standardized sequence tensors to `max_len = 200` using post-padding and post-truncating (`shape=(None, 200)`).
4. **Network Topology (Model 2):**
   * `Embedding(vocab_size, 128, trainable=True)` → `SpatialDropout1D(0.2)` → `LSTM(64, dropout=0.2)` → `Dense(1, activation='sigmoid')`.
   * Compiled with **Adam** optimizer, **Binary Cross-Entropy** loss, `EarlyStopping`, and `ReduceLROnPlateau`.

---

## 📁 Repository Structure

```text
imdb-sentiment-analysis/
├── index.html                  # Interactive Sentiment Inference & Telemetry Dashboard (GitHub Pages)
├── IMDB_Sentiment_LSTM.ipynb   # Full Google Colab / Jupyter Notebook training pipeline
├── README.md                   # Project documentation & experimental summary
└── .gitignore                  # Excludes Kaggle API credentials, datasets, and checkpoints
```

---

## 🚀 Running the Notebook Locally or on Google Colab

1. **Clone the repository:**
   ```bash
   git clone https://github.com/rsyadhanafi/imdb-sentiment-analysis.git
   cd imdb-sentiment-analysis
   ```
2. **Install dependencies:**
   ```bash
   pip install tensorflow gensim nltk pandas numpy scikit-learn matplotlib seaborn
   ```
3. **Configure Kaggle API:**
   * Place your personal `kaggle.json` credential file in `~/.kaggle/kaggle.json` (or upload it when prompted in Google Colab) to download the **IMDB Dataset of 50K Movie Reviews**.
4. **Launch the Interactive Dashboard locally:**
   * Simply open `index.html` in any modern web browser.

---

## 👨‍💻 Author

**Irsyad Hanafi** — Machine Learning & Software Engineer  
- GitHub: [@rsyadhanafi](https://github.com/rsyadhanafi)