import streamlit as st
import joblib
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Load model and vectorizer
model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

stop_words = set(stopwords.words('english'))

# Preprocessing function
def preprocess(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|[^a-zA-Z\s]", "", text)
    tokens = word_tokenize(text)
    filtered = [word for word in tokens if word not in stop_words]
    return " ".join(filtered)

# Streamlit UI
st.title("📰 Fake News Detector")
st.write("Check if a news headline is real or fake")

user_input = st.text_area("Enter news headline")

if st.button("Check"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        clean_input = preprocess(user_input)
        vectorized_input = vectorizer.transform([clean_input]).toarray()
        prediction = model.predict(vectorized_input)[0]
        
        if prediction == 0:
            st.error("🔴 This is likely **Fake News**!")
        else:
            st.success("🟢 This seems to be **Real News**!")
