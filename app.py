import streamlit as st
import pandas as pd
import pickle
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords')
words = stopwords.words("english")
stemmer = PorterStemmer()

st.title('hello')
st.write('news classification')

with open('LogisticRegression.pickle', 'rb') as file:
    model = pickle.load(file)

# taking value from user
data = st.text_area("enter news for classification")

if st.button('submit'):
    d = {'news': [data]}
    df = pd.DataFrame(d)

    df['predict_news'] = list(map(lambda x: " ".join([i for i in x.lower().split() if i not in words]), df['news']))
    df['predict_news'] = df['predict_news'].apply(lambda x: " ".join([stemmer.stem(i) for i in re.sub("[^a-zA-Z]", " ", x).split() if i not in words]).lower())

    predict_news_cat = model.predict(df['predict_news'])

    st.write(df)
    st.write(f"Prediction: {predict_news_cat}")