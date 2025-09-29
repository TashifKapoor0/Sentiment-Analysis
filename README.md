1. 📊 Sentiment Analysis Chatbot

This project is an interactive **Streamlit web app** that performs sentiment analysis on user-provided comments.  
The chatbot uses **TF-IDF Vectorization** and a **Naive Bayes Classifier** to classify text as **Positive, Neutral, or Negative**.

2. 🚀 Features

- User-friendly **Streamlit interface**
- Real-time **sentiment prediction** for any comment
- Supports **three sentiment classes**:
  - 😊 Positive  
  - 😐 Neutral  
  - 😡 Negative
- Pre-trained on a sample dataset (`sentiment_data.csv`)

3. 📂 Dataset

The project uses a CSV file (`sentiment_data.csv`) with the following structure:

| Comment                        | Sentiment |
|--------------------------------|-----------|
| "The product is amazing!"       | 2 (Positive) |
| "It was okay, nothing special." | 1 (Neutral)  |
| "Worst experience ever!"        | 0 (Negative) |

4. 🛠️ Installation & Setup:

1. Clone the repository:
   git clone https://github.com/<your-username>/sentiment-analysis-chatbot.git
   cd sentiment-analysis-chatbot

2. Create a virtual environment (optional but recommended):

python -m venv venv
source venv/bin/activate   # On Mac/Linux
venv\Scripts\activate      # On Windows

3. Install dependencies:

pip install -r requirements.txt

4. ▶️ Run the App:

Start the Streamlit app with:
streamlit run app.py

5. 🖼️ Demo:

The interface looks like this:

A text area to enter a comment
A button to analyze sentiment
The predicted sentiment displayed with styling

6. 📌 Example Usage:

Input:
"I love this app, it's super helpful!"

Output:
Sentiment: Positive