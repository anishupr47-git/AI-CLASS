import streamlit as st
import pandas as pd
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from fastapi import FastAPI

# Setup
nltk.download('stopwords')
words = stopwords.words("english")
stemmer = PorterStemmer()

# Streamlit UI
st.title('hello')
st.write('news classification')

# Load Model
with open('LogisticRegression.pickle', 'rb') as file:
    model = pickle.load(file)

app = FastAPI()

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.get("/predict")
def predict_news(text: str):
    d = {'news': [text]}
    df = pd.DataFrame(d)

    df['predict_news'] = list(map(lambda x: " ".join([i for i in x.lower().split() if i not in words]), df['news']))
    df['predict_news'] = df['predict_news'].apply(lambda x: " ".join([stemmer.stem(i) for i in re.sub("[^a-zA-Z]", " ", x).split() if i not in words]).lower())

    predict_news_cat = model.predict(df['predict_news'])

    return {
        "text": text, 
        "prediction": str(predict_news_cat[0])
    }