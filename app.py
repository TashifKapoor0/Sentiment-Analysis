import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import re

# Load and preprocess data
@st.cache_data
def load_data():
    data = pd.read_csv("sentiment_data.csv", encoding='latin-1')
    # Keep only relevant columns
    data = data[['Comment', 'Sentiment']]
    # Split into train and test (80-20 split as an example)
    train_data = data.sample(frac=0.8, random_state=42)
    test_data = data.drop(train_data.index)
    return train_data, test_data

# Train model
@st.cache_data
def train_model(train_data):
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    X_train = vectorizer.fit_transform(train_data['Comment'].fillna(''))
    y_train = train_data['Sentiment']
    model = MultinomialNB()
    model.fit(X_train, y_train)
    return model, vectorizer

# Predict sentiment
def predict_sentiment(model, vectorizer, text):
    text_clean = re.sub(r'[^\w\s]', '', text.lower())
    X = vectorizer.transform([text_clean])
    sentiment = model.predict(X)[0]
    sentiment_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
    return sentiment_map.get(sentiment, 'unknown')

# Streamlit UI
st.title("Sentiment Analysis Chatbot")
st.write("Enter a comment, and I'll analyze its sentiment!")

train_data, test_data = load_data()
model, vectorizer = train_model(train_data)

user_input = st.text_area("Your comment:", height=100)
if st.button("Analyze"):
    if user_input:
        sentiment = predict_sentiment(model, vectorizer, user_input)
        st.success(f"Sentiment: **{sentiment}**")
    else:
        st.warning("Please enter a comment to analyze.")

st.markdown("""
    <style>
    .stApp {
        background-color: #f0f2f6;
        padding: 20px;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        padding: 10px 20px;
        border: none;
        border-radius: 5px;
    }
    .stTextArea>label {
        font-size: 18px;
        color: #333;
    }
    .stTextArea textarea {
        border: 2px solid #4CAF50;
        border-radius: 5px;
    }
    .stSuccess {
        background-color: #e6ffe6;
        padding: 10px;
        border-radius: 5px;
    }
    </style>
    """, unsafe_allow_html=True)