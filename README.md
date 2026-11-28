# Project-10-Movie-Recommendations


Welcome to **Project 10: Movie Recommendations**. This repository hosts a complete recommender engine comparing three key approaches: Text-driven **Content-Based Filtering**, linear latent factorization using **Truncated SVD**, and a non-linear deep learning **Neural Autoencoder**.

---

## 🚀 Project Overview

This system leverages the TMDB 5000 Movies and Credits datasets to recommend similar films based on user queries. 

### Recommendation Engines Built:
1. **Content-Based Filtering (NLP):** Parses movie plots and genres to extract textual similarity profiles using standard **TF-IDF Vectorization** and **Cosine Similarity**.
2. **Collaborative Proxy via Truncated SVD:** Reduces 3 key interaction statistics (popularity, vote counts, and vote averages) to a dense **2D latent engagement space** to isolate linear audience attraction vectors.
3. **Deep Learning Autoencoder:** Maps multi-dimensional interaction factors down to a highly constrained **2-dimensional bottleneck layer** using neural layers (`relu` -> `relu` -> `sigmoid`), training for 50 epochs to capture complex non-linear similarity patterns.

---

## 🛠️ Tech Stack & Libraries Used
- **Data Engineering:** `pandas`, `numpy`, `ast`
- **Machine Learning & NLP:** `scikit-learn` (`TfidfVectorizer`, `cosine_similarity`, `MinMaxScaler`, `TruncatedSVD`)
- **Deep Learning:** `TensorFlow` / `Keras` (`Model`, `Input`, `Dense`)
- **Data Visualization:** `matplotlib`, `seaborn`

---

## 📊 Model Evaluation Summary

When queried with **"Avatar"**, here is how the three distinct recommendation layers performed:

| Content-Based Filtering | SVD (Collaborative Proxy) | Autoencoder (Deep Learning) |
| :--- | :--- | :--- |
| 1. Apollo 18 | 1. Interstellar | 1. The Avengers |
| 2. Beowulf | 2. The Avengers | 2. Deadpool |
| 3. The Helix... Loaded | 3. Inception | 3. Fight Club |

### Insights:
- **Content-Based Filtering** succeeds in finding niche, narrative-aligned films sharing similar sci-fi tropes or narrative themes.
- **Collaborative Proxies (SVD & Autoencoder)** cluster mainstream cinematic blockbusters based purely on aggregate audience metrics, scaling smoothly from linear factorizations up to high-capacity non-linear latent spaces.

---

## 📦 Quick Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Loopinlogix/Project-10-Movie-Recommendations.git
   cd Project-10-Movie-Recommendations
   ```

2. **Run the Notebook:**
   Open the notebook `Movie_Recommendations_Assignment.ipynb` using Google Colab or your local Jupyter environment and run all cells.
"""

with open('/content/Project-10-Movie-Recommendations/README.md', 'w', encoding='utf-8') as f:
    f.write(readme_content)

print("Successfully created and updated README.md!")
