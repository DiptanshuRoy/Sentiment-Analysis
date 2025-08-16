import streamlit as st
import torch
from pathlib import Path
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

# Load tokenizer
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

# Load model - Fix the model loading
model_path = Path("../models/model.pth")

# Option 1: If you saved the entire model
try:
    model = torch.load(model_path, map_location='cpu')
except:
    # Option 2: If you saved only state_dict, load base model first
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", 
        num_labels=2  # Adjust based on your number of classes
    )
    model.load_state_dict(torch.load(model_path, map_location='cpu'))

model.eval()

# Define class labels (customize based on your model)
class_labels = {0: "Negative", 1: "Positive"}  # Adjust as needed

st.title("Sentiment Analysis")
st.write("This is a simple sentiment analysis app.")

text = st.text_area("Enter text", "")

if st.button("Analyze"):
    if text.strip():  # Check if text is not empty
        with torch.no_grad():
            inputs = tokenizer(
                text, 
                return_tensors="pt", 
                padding=True, 
                truncation=True,
                max_length=512  # Add max_length for safety
            )
            outputs = model(**inputs)
            logits = outputs.logits
            predicted_class = logits.argmax().item()
            
            # Get probability scores
            probabilities = torch.softmax(logits, dim=-1)
            confidence = probabilities.max().item()
            
            st.write(f"Predicted sentiment: {class_labels.get(predicted_class, f'Class {predicted_class}')}")
            st.write(f"Confidence: {confidence:.2%}")
            
            # Optional: Show probabilities for all classes
            st.write("Probabilities:")
            for i, prob in enumerate(probabilities[0]):
                label = class_labels.get(i, f'Class {i}')
                st.write(f"  {label}: {prob.item():.2%}")
    else:
        st.warning("Please enter some text to analyze.")