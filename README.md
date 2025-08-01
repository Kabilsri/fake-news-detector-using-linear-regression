# 📰 Fake News Detector using AI

This project is a machine learning-based Fake News Detector that classifies news headlines as **Real** or **Fake** using NLP techniques and models like **Logistic Regression**, **Random Forest**, and **Naive Bayes**.

Built with:
- Python
- Scikit-learn
- NLTK
- Streamlit (for UI)

---

## 🚀 Features

- Clean and preprocess raw news text
- Vectorize text using TF-IDF
- Train and compare multiple models:
  - Logistic Regression
  - Random Forest Classifier
  - Multinomial Naive Bayes
- Interactive Web UI using Streamlit
- Displays prediction instantly: 🔴 Fake or 🟢 Real

---

## 📊 Demo

![demo-screenshot](screenshot.png)

---

## 🗂 Dataset

Dataset used from [Kaggle – Fake and Real News Dataset](https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset):

- `Fake.csv` – News labeled as fake
- `True.csv` – News labeled as real

---

## ⚙️ How It Works

1. **Preprocess** the input text (remove noise, stopwords)
2. **Vectorize** text using TF-IDF
3. **Train** classification models
4. **Save** model and vectorizer using `joblib`
5. **Load** model in Streamlit for real-time prediction

---

## 🛠️ Tech Stack

| Component   | Tool/Library             |
|-------------|--------------------------|
| Language    | Python                   |
| NLP         | NLTK                     |
| ML Models   | scikit-learn             |
| UI          | Streamlit                |
| Storage     | joblib (for models)      |

---

## 🧪 Run Locally

### 1. Clone Repo
```bash
git clone https://github.com/yourusername/fake-news-detector.git
cd fake-news-detector
