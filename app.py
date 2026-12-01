
import streamlit as st
import pickle
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Toxic Comment Classification",
    page_icon="🛡️",
    layout="centered"
)


# ---------------- CONSTANTS ----------------

LABELS = [
    "Toxic",
    "Severe Toxic",
    "Obscene",
    "Threat",
    "Insult",
    "Identity Hate"
]

MAX_LEN = 200

MODEL_FILES = {
    "Logistic Regression": "logistic_model.pkl",
    "LSTM": "lstm_model.keras",
    "GRU": "gru_model.keras",
    "BiLSTM": "bilstm_model.keras"
}


# ---------------- NLTK SETUP ----------------

@st.cache_resource
def setup_nltk():

    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)

    return (
        set(stopwords.words("english")),
        WordNetLemmatizer()
    )


stop_words, lemmatizer = setup_nltk()


# ---------------- TEXT CLEANING ----------------

def clean_text(text):

    text = text.lower()

    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return ' '.join(words)


# ---------------- LOAD MODELS ----------------

@st.cache_resource
def load_logistic():

    with open("logistic_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    return model, vectorizer


@st.cache_resource
def load_dl_model(model_path):

    return load_model(model_path)


@st.cache_resource
def load_tokenizer():

    with open("tokenizer.pkl", "rb") as f:
        return pickle.load(f)


# ---------------- HEADER ----------------

st.title("🛡️ Toxic Comment Classification")

st.markdown("""
Detect harmful language using Natural Language Processing,
Machine Learning and Deep Learning models.

Select a model, enter a comment and analyze its toxicity.
""")

st.divider()


# ---------------- MODEL SELECTION ----------------

st.subheader("1. Select Your Model")

model_choice = st.selectbox(
    "Choose one of the four classification models:",
    options=[
        "Logistic Regression",
        "LSTM",
        "GRU",
        "BiLSTM"
    ],
    index=0
)

st.info(f"Selected Model: **{model_choice}**")


# ---------------- COMMENT INPUT ----------------

st.subheader("2. Enter Your Comment")

comment = st.text_area(
    "Comment",
    placeholder="Type or paste your comment here...",
    height=150
)


# ---------------- THRESHOLD ----------------

threshold = st.slider(
    "Select Prediction Threshold",
    min_value=0.1,
    max_value=0.9,
    value=0.5,
    step=0.05
)


# ---------------- PREDICTION ----------------

if st.button("🔍 Analyze Comment", use_container_width=True):

    if not comment.strip():

        st.warning("Please enter a comment.")

    else:

        try:

            with st.spinner(f"Analyzing with {model_choice}..."):

                # LOGISTIC REGRESSION

                if model_choice == "Logistic Regression":

                    model, vectorizer = load_logistic()

                    cleaned_comment = clean_text(comment)

                    transformed = vectorizer.transform(
                        [cleaned_comment]
                    )

                    predictions = model.predict_proba(
                        transformed
                    )[0]

                # LSTM / GRU / BiLSTM

                else:

                    model = load_dl_model(
                        MODEL_FILES[model_choice]
                    )

                    tokenizer = load_tokenizer()

                    sequence = tokenizer.texts_to_sequences(
                        [comment]
                    )

                    padded = pad_sequences(
                        sequence,
                        maxlen=MAX_LEN,
                        padding="post",
                        truncating="post"
                    )

                    predictions = model.predict(
                        padded,
                        verbose=0
                    )[0]

            # ---------------- RESULTS ----------------

            st.divider()

            st.subheader("3. Prediction Results")

            detected = [
                label
                for label, score in zip(LABELS, predictions)
                if score >= threshold
            ]

            if detected:

                st.error("⚠️ Toxic Content Detected!")

                st.write("Detected Categories:")

                for label in detected:
                    st.write(f"🔴 {label}")

            else:

                st.success("✅ No Toxic Categories Detected")

            # ---------------- SCORES ----------------

            st.divider()

            st.subheader("Category-wise Prediction Scores")

            for label, score in zip(LABELS, predictions):

                st.write(f"**{label}**")

                st.progress(float(score))

                st.caption(f"{score * 100:.2f}%")

            # ---------------- SUMMARY ----------------

            st.divider()

            st.subheader("Analysis Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric("Selected Model", model_choice)

            col2.metric("Detected Categories", len(detected))

            col3.metric("Threshold", f"{threshold:.2f}")

            st.caption(
                "Prediction scores are model-estimated probabilities."
            )

        except FileNotFoundError as e:

            st.error(f"Model file not found: {e}")

        except Exception as e:

            st.error(f"Prediction Error: {e}")


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    """
    **Toxic Comment Classification using NLP**

    Python | Scikit-learn | TensorFlow | LSTM | GRU |
    BiLSTM | Streamlit
    """
)
