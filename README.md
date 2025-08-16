# 📝 Sentiment Analysis with LSTM & BERT

This project implements **Sentiment Analysis** on multiple text datasets using **deep learning (LSTM)** and **transformers (DistilBERT)**. A **Streamlit frontend** is included for interactive prediction.

---

## 📊 Datasets Used

1.  **IMDB Movie Reviews** (binary: positive / negative)
    * **Download:** [Stanford AI Lab](https://ai.stanford.edu/~amaas/data/sentiment/)
    * 25,000 training reviews
    * 25,000 test reviews

2.  **Twitter US Airline Sentiment** (positive / negative / neutral — *neutral class was dropped for this project*)
    * **Download:** [Kaggle](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)

3.  **Yelp Review Polarity** (binary: positive / negative)
    * **Download:** [Kaggle](https://www.kaggle.com/datasets/yelp-dataset/yelp-review-polarity)

---

## ⚙️ Models Implemented

* **LSTM (Long Short-Term Memory RNN)**
    * Built using PyTorch.
    * Trained on the IMDB & Twitter datasets.

* **DistilBERT (a distilled version of BERT)**
    * Fine-tuned on the Yelp & IMDB datasets using the Hugging Face `transformers` library.
    * Provides state-of-the-art performance with lower computational cost than larger models like BERT-base.

---

## 💻 Project Structure
Of course. Here is the content formatted as a complete README.md file. You can copy and paste the text below directly into a file named README.md in your project's root directory.

Markdown

# 📝 Sentiment Analysis with LSTM & BERT

This project implements **Sentiment Analysis** on multiple text datasets using **deep learning (LSTM)** and **transformers (DistilBERT)**. A **Streamlit frontend** is included for interactive prediction.

---

## 📊 Datasets Used

1.  **IMDB Movie Reviews** (binary: positive / negative)
    * **Download:** [Stanford AI Lab](https://ai.stanford.edu/~amaas/data/sentiment/)
    * 25,000 training reviews
    * 25,000 test reviews

2.  **Twitter US Airline Sentiment** (positive / negative / neutral — *neutral class was dropped for this project*)
    * **Download:** [Kaggle](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)

3.  **Yelp Review Polarity** (binary: positive / negative)
    * **Download:** [Kaggle](https://www.kaggle.com/datasets/yelp-dataset/yelp-review-polarity)

---

## ⚙️ Models Implemented

* **LSTM (Long Short-Term Memory RNN)**
    * Built using PyTorch.
    * Trained on the IMDB & Twitter datasets.

* **DistilBERT (a distilled version of BERT)**
    * Fine-tuned on the Yelp & IMDB datasets using the Hugging Face `transformers` library.
    * Provides state-of-the-art performance with lower computational cost than larger models like BERT-base.

---

## 💻 Project Structure

RNN/
│
├── app/                  # Streamlit applications
│   ├── app.py            # Main interactive app
│   └── app2.py           # (Optional) Secondary app
│
├── data/                 # Raw and processed datasets
│
├── model/                # Model scripts, definitions, and saved weights
│   ├── distil.py         # DistilBERT training & inference script
│   ├── lstm_sentiment.pt # Saved LSTM model state dictionary
│   ├── model.pth         # Saved DistilBERT model state dictionary
│   └── model.py          # PyTorch model class definitions (e.g., LSTM)
│
├── notebook/             # Jupyter notebooks for experimentation and analysis
│
└── venv/                 # Python virtual environment

---

## 🚀 Running the Project

### 1. Setup Environment

First, clone the repository and navigate into the project directory:

```bash
git clone <your-repository-url>
cd RNN

python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`

pip install -r requirements.txt

3. Run the Streamlit App
Launch the interactive web application:

Bash

streamlit run app/app.py
Navigate to the local URL provided by Streamlit (usually http://localhost:8501) in your web browser.

🌐 Frontend
The frontend is built with Streamlit and allows users to:

Select either the LSTM or DistilBERT model for inference.

Input custom text (e.g., a movie review, a product comment).

Receive a real-time sentiment prediction (Positive or Negative).

📈 Future Work
[ ] Add a model comparison dashboard in Streamlit to visualize performance metrics.

[ ] Deploy the application on Hugging Face Spaces or Streamlit Cloud for public access.

[ ] Extend the datasets and models to support multi-class sentiment classification (e.g., Positive, Negative, Neutral, Very Positive).

[ ] Containerize the application using Docker for easier deployment and reproducibility.

📬 References
IMDB Sentiment Dataset: Link

Twitter US Airline Sentiment: Link

Yelp Review Polarity: Link