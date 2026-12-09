# Toxic Comment Classification Using Deep Learning

## 📌 Project Overview

Toxic Comment Classification is a Natural Language Processing (NLP) project that identifies toxic and harmful comments in online text. The project uses Deep Learning techniques to classify comments and compares three different RNN architectures: LSTM, GRU, and BiLSTM to evaluate their effectiveness in detecting toxic content.

## 🎯 Key Features

- Text preprocessing and cleaning.
- Tokenization and text vectorization.
- Deep learning-based text classification.
- Implementation of LSTM, GRU, and BiLSTM architectures.
- Comparative evaluation of multiple deep learning models.
- Classification of toxic and non-toxic comments.
- Performance analysis using evaluation metrics.

## 🛠️ Technologies Used

- Python
- Natural Language Processing (NLP)
- TensorFlow / Keras
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn
- Jupyter Notebook

## ⚙️ Project Workflow

1. **Data Collection:** Load the toxic comment dataset.
2. **Data Preprocessing:** Handle missing values, clean text, and remove unnecessary characters.
3. **Tokenization:** Convert text into tokens and prepare sequences for deep learning models.
4. **Padding:** Ensure uniform sequence lengths for model training.
5. **Model Building:** Implement LSTM, GRU, and BiLSTM architectures.
6. **Model Training:** Train each architecture using the processed dataset.
7. **Model Evaluation:** Compare model performance using multiple evaluation metrics.
8. **Prediction:** Classify comments based on their toxicity.

## 🧠 Deep Learning Models

This project implements and compares three Recurrent Neural Network architectures:

### 1. LSTM (Long Short-Term Memory)
Uses memory cells and gating mechanisms to capture long-term dependencies in sequential text data.

### 2. GRU (Gated Recurrent Unit)
Uses update and reset gates to learn sequential patterns with a simpler architecture than LSTM.

### 3. BiLSTM (Bidirectional LSTM)
Processes text in both forward and backward directions to capture contextual information from both sides of a sequence.

## 📊 Model Evaluation

The three models are evaluated and compared using the following metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

### Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| LSTM | 0.90 | 0.89 | 0.71 | 0.79 |
| GRU | 0.89 | 0.86 | 0.75 | 0.80 |
| BiLSTM | 0.88 | 0.84 | 0.76 | 0.80 |

*Replace the placeholders with your actual evaluation results.*

## 📂 Project Structure

```text
Toxic-Comment-Classification/
│
├── dataset/
├── notebooks/
├── models/
├── app.py
├── requirements.txt
└── README.md
```

*Note: Adjust the structure based on your actual repository files.*

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Udayshaka/Toxic_comment_classification
cd Toxic-Comment-Classification
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
```

### 3. Activate the Environment

**Mac/Linux:**
```bash
source .venv/bin/activate
```

**Windows:**
```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Project

If using Jupyter Notebook:

```bash
jupyter notebook
```

If using Streamlit:

```bash
streamlit run app.py
```

## 🔮 Future Enhancements

- Implement Transformer-based models such as BERT.
- Improve classification performance through hyperparameter tuning.
- Develop a real-time toxic comment detection application.
- Extend classification to multiple toxic categories.
- Integrate the model with online platforms for automated content moderation.

## 👨‍💻 Author

**Shaka Uday**

GitHub: [Udayshaka](https://github.com/Udayshaka)

---

*This project demonstrates the application of Natural Language Processing and Deep Learning for automated toxic comment detection and safer online communication.*