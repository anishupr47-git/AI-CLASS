import json
import pickle
import random
import numpy as np
import tensorflow as tf
from fastapi import FastAPI
from pydantic import BaseModel
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = FastAPI()

model = tf.keras.models.load_model('my_model.keras')

with open('tokenizer.pickle', 'rb') as handle:
    tokenizer = pickle.load(handle)

with open('label_encoder.pickle', 'rb') as enc:
    lbl_encoder = pickle.load(enc)

with open('intent_dataset_500.json') as file:
    data = json.load(file)

responses = {intent['tag']: intent['responses'] for intent in data['intents']}

class ChatRequest(BaseModel):
    message: str

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    msg = request.message
    
    seq = tokenizer.texts_to_sequences([msg])
    padded = pad_sequences(seq, maxlen=model.input_shape[1], padding='post')
    
    print(padded)
    pred = model.predict(padded, verbose=0)
    print(pred)
    print(np.argmax(pred))
    
    tag = lbl_encoder.inverse_transform([np.argmax(pred)])
    print(tag)
    
    response = random.choice(responses[tag[0]])
    return {"reply": response, "tag": tag[0]}