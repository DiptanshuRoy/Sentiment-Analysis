import streamlit as st
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn as nn

# === Base directory (RNN folder) ===
BASE_DIR = Path(__file__).resolve().parent.parent

# === Model paths ===
bert_model_path = BASE_DIR / "model" / "model.pth"
lstm_model_path = BASE_DIR / "model" / "lstm_sentiment.pt"

# === Load tokenizer ===
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

# === DistilBERT loader ===
@st.cache_resource
def load_bert_model():
    if not bert_model_path.exists():
        st.error(f"DistilBERT model not found at {bert_model_path}")
        st.stop()
    
    try:
        # Try loading the complete model first
        loaded_data = torch.load(bert_model_path, map_location="cpu")
        
        # Check if it's a complete model or just state_dict
        if hasattr(loaded_data, 'eval'):
            # Complete model
            model = loaded_data
        else:
            # State dict - create model and load weights
            model = AutoModelForSequenceClassification.from_pretrained(
                "distilbert-base-uncased", num_labels=2
            )
            model.load_state_dict(loaded_data)
            
    except Exception as e:
        st.error(f"Error loading DistilBERT model: {str(e)}")
        st.stop()
        
    model.eval()
    return model

# === LSTM model definition ===
class LSTMSentiment(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim, num_layers=3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        embedded = self.embedding(x)
        _, (hidden, _) = self.lstm(embedded)
        return self.fc(hidden[-1])

# === LSTM loader ===
@st.cache_resource
def load_lstm_model():
    if not lstm_model_path.exists():
        st.error(f"LSTM model not found at {lstm_model_path}")
        st.stop()

    try:
        # Try loading complete model first
        loaded_data = torch.load(lstm_model_path, map_location="cpu")
        
        if hasattr(loaded_data, 'eval'):
            # Complete model
            model = loaded_data
        else:
            # State dict - need to infer architecture from saved weights
            state_dict = loaded_data
            
            # Infer parameters from state_dict
            vocab_size = state_dict['embedding.weight'].shape[0]  # 30522
            embed_dim = state_dict['embedding.weight'].shape[1]   # 128
            hidden_dim = state_dict['fc.weight'].shape[1]         # Hidden dimension
            output_dim = state_dict['fc.weight'].shape[0]         # 2
            
            # Count LSTM layers by checking for weight keys
            num_layers = 1
            layer_num = 1
            while f'lstm.weight_ih_l{layer_num}' in state_dict:
                num_layers += 1
                layer_num += 1
            
            # Create model with correct architecture
            model = LSTMSentiment(vocab_size, embed_dim, hidden_dim, output_dim, num_layers)
            model.load_state_dict(state_dict)
            
    except Exception as e:
        st.error(f"Error loading LSTM model: {str(e)}")
        st.stop()
        
    model.eval()
    return model

# === LSTM text preprocessing function ===
def preprocess_for_lstm(text, max_length=100):
    """
    Convert text to token IDs for LSTM model.
    Uses DistilBERT tokenizer since the model was trained with vocab_size=30522
    """
    # Use the same tokenizer but extract only input_ids
    inputs = tokenizer(
        text, 
        return_tensors="pt", 
        padding="max_length", 
        truncation=True, 
        max_length=max_length
    )
    
    # The LSTM was trained with DistilBERT tokenizer (vocab_size=30522)
    token_ids = inputs['input_ids']
    
    return token_ids

# === Streamlit UI ===
st.title("🎭 Sentiment Analysis")
st.write("Choose a model and analyze the sentiment of your text!")

model_choice = st.selectbox("Select Model", ["DistilBERT", "LSTM"])
text = st.text_area("Enter text to analyze", "", height=100)

if st.button("🔍 Analyze Sentiment"):
    if not text.strip():
        st.warning("⚠️ Please enter some text to analyze.")
    else:
        with st.spinner(f"Analyzing with {model_choice}..."):
            try:
                with torch.no_grad():
                    if model_choice == "DistilBERT":
                        model = load_bert_model()
                        inputs = tokenizer(
                            text, 
                            return_tensors="pt", 
                            padding=True,
                            truncation=True, 
                            max_length=512
                        )
                        outputs = model(**inputs)
                        logits = outputs.logits
                        
                    else:  # LSTM
                        model = load_lstm_model()
                        token_ids = preprocess_for_lstm(text)
                        logits = model(token_ids)

                    predicted_class = logits.argmax().item()
                    probabilities = torch.softmax(logits, dim=-1)
                    confidence = probabilities.max().item()

                    class_labels = {0: "Negative 😞", 1: "Positive 😊"}
                    
                    # Display results
                    st.success("Analysis Complete!")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("Prediction", class_labels.get(predicted_class, f'Class {predicted_class}'))
                    
                    with col2:
                        st.metric("Confidence", f"{confidence:.1%}")
                    
                    st.write("**Detailed Probabilities:**")
                    for i, prob in enumerate(probabilities[0]):
                        label = class_labels.get(i, f'Class {i}')
                        st.write(f"  {label}: {prob.item():.2%}")
                        
            except Exception as e:
                st.error(f"Error during analysis: {str(e)}")
                
# === Footer ===
st.markdown("---")
st.markdown("*Built with Streamlit and PyTorch* 🚀")