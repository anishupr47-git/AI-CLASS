import streamlit as st
import pandas as pd
st.title('hello')
st.write('news classification')
#taking value from user
data=st.text_area("enter news for classification")
if st.button('submit'):
 d={'news':[data]}
 df=pd.DataFrame(d)
 st.write(df)