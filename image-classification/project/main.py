# from typing import Annotated
# from fastapi import FastAPI, File, UploadFile, HTTPException
# import streamlit as st
# import tensorflow as tf
# import keras
# import numpy as np
# import io
# from keras.preprocessing import image
# from tensorflow.keras.preprocessing.image import load_img
# app = FastAPI()
# model = keras.models.load_model('cat_dog.keras')
# @app.post("/upload-image/")
# async def upload_image(file: Annotated[UploadFile, File()]):
#     # Basic validation: check if the file is an image
#     if not file.content_type.startswith("image/"):
#         raise HTTPException(status_code=400, detail="File must be an image")
    
#     # Read the file content
#     content = await file.read()
#     test_image = load_img(io.BytesIO(content), target_size=(64, 64, 3))
#     test_image = image.img_to_array(test_image)
#     test_image = np.expand_dims(test_image, axis=0)
    
#     result = model.predict(test_image)
#     print(result)
    
#     result_idx = np.argmax(result)
#     # output = class_labels[result_idx]
#     output = result[0][0]
#     if output < 0.5:
#         output = "cat"
#     else:
#         output = "dog"
    
#     return {
#         "filename": file.filename,
#         "content_type": file.content_type,
#         "size": len(content),
#         "output":output
#     }
import shutil
from pathlib import Path
from fastapi import FastAPI, UploadFile, File
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import load_img, img_to_array

app = FastAPI()

model = tf.keras.models.load_model('cat_dog.keras')

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

@app.post("/save-image/")
async def save_image(file: UploadFile = File(...)):
    destination = UPLOAD_DIR / file.filename
    
    # Save file to disk
    with destination.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    # Load and process image
    test_image = load_img(destination, target_size=(64, 64, 3))
    test_image = image.img_to_array(test_image)
    test_image = np.expand_dims(test_image, axis=0)
    
    # Predict
    result = model.predict(test_image)
    output = result[0][0]
    
    # Simple if-else logic
    if output < 0.5:
        prediction = "Cat"
    else:
        prediction = "Dog"
   
    return {
        "info": f"File saved to {destination}",
        "output": prediction
    }

