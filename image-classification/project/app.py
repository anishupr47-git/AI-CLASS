import streamlit as st
import tensorflow as tf
import keras
import numpy as np
from keras.preprocessing import image
from tensorflow.keras.preprocessing.image import load_img
from PIL import Image

st.title("CatVsDog")

model = keras.models.load_model('cat_dog.keras')

path = st.file_uploader("upload")

if st.button("predict"):
    
        class_labels = {0: "cat", 1: "dog"}
        
        test_image = load_img(path, target_size=(64, 64, 3))
        test_image = image.img_to_array(test_image)
        test_image = np.expand_dims(test_image, axis=0)
        
        result = model.predict(test_image)
        print(result)
        
        result_idx = np.argmax(result)
        # output = class_labels[result_idx]
        output = result[0][0]
        if output <0.5:
                output="cat"
        else:
                output="dog"
        
        st.write(f"Result: {output}")
        print(output)
        st.image(path)
  