
import streamlit as st
import pickle
import re
import nltk
import numpy as np

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from huggingface_hub import hf_hub_download


# ---------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Toxic Comment Classification",
    page_icon="🛡️",
    layout="centered"
)

st.title("🛡️ Toxic Comment Classification")
st.write(
    "Detect toxic comments using Machine Learning "
    "and Deep Learning models."
)


# ---------------------------------
# 2. CONFIGURATION
# ---------------------------------

# CHANGE THIS TO YOUR HUGGING FACE USERNAME
REPO_ID = "shakauday2005/toxic-comment-classification-models"

MAX_LEN = 200

LABELS = [
    "Toxic",
    "Severe Toxic",
    "Obscene",
    "Threat",
    "Insult",
    "Identity Hate"
]

MODEL_FILES = {
    "LSTM": "lstm_model.keras",
    "GRU": "gru_model.keras",
    "BiLSTM": "bilstm_model.keras"
}


# ---------------------------------
# 3. NLTK SETUP
# ---------------------------------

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


# ---------------------------------
# 4. TEXT PREPROCESSING
# ---------------------------------

def clean_text(text):

    text = text.lower()

    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)


# ---------------------------------
# 5. LOAD LOGISTIC REGRESSION
# ---------------------------------

@st.cache_resource
def load_logistic():

    with open("logistic_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    return model, vectorizer


# ---------------------------------
# 6. LOAD TOKENIZER
# ---------------------------------

@st.cache_resource
def load_tokenizer():

    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    return tokenizer


# ---------------------------------
# 7. DOWNLOAD AND LOAD DL MODELS
# ---------------------------------

@st.cache_resource
def load_dl_model(model_name):

    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=MODEL_FILES[model_name]
    )

    model = load_model(
        model_path,
        compile=False
    )

    return model


# ---------------------------------
# 8. PREDICTION FUNCTIONS
# ---------------------------------

def logistic_prediction(comment):

    model, vectorizer = load_logistic()

    cleaned_comment = clean_text(comment)

    vectorized_text = vectorizer.transform(
        [cleaned_comment]
    )

    predictions = model.predict_proba(vectorized_text)

    # Handle OneVsRest and multi-output classifiers
    if isinstance(predictions, list):

        scores = []

        for prediction in predictions:
            scores.append(float(prediction[0][-1]))

        return np.array(scores)

    predictions = np.asarray(predictions)

    return predictions.reshape(1, -1)[0]


def deep_learning_prediction(comment, model_name):

    model = load_dl_model(model_name)

    tokenizer = load_tokenizer()

    sequence = tokenizer.texts_to_sequences([comment])

    padded_sequence = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    predictions = model.predict(
        padded_sequence,
        verbose=0
    )

    return np.asarray(predictions).reshape(-1)


# ---------------------------------
# 9. MODEL SELECTION
# ---------------------------------

st.subheader("1. Select Your Model")

model_choice = st.selectbox(
    "Choose a classification model:",
    [
        "Logistic Regression",
        "LSTM",
        "GRU",
        "BiLSTM"
    ]
)

st.info(f"Selected Model: {model_choice}")


# ---------------------------------
# 10. INPUT COMMENT
# ---------------------------------

st.subheader("2. Enter Your Comment")

comment = st.text_area(
    "Enter a comment to analyze:",
    placeholder="Type your comment here...",
    height=150
)


# ---------------------------------
# 11. THRESHOLD
# ---------------------------------

st.subheader("3. Classification Threshold")

threshold = st.slider(
    "Adjust threshold",
    min_value=0.1,
    max_value=0.9,
    value=0.5,
    step=0.05
)

st.caption(
    "Lower threshold flags more comments. "
    "Higher threshold makes classification stricter."
)


# ---------------------------------
# 12. CLASSIFY BUTTON
# ---------------------------------

if st.button("Analyze Comment", type="primary"):

    if not comment.strip():

        st.warning("Please enter a comment first.")

    else:

        try:

            with st.spinner(
                f"Analyzing using {model_choice}..."
            ):

                if model_choice == "Logistic Regression":

                    scores = logistic_prediction(comment)

                else:

                    scores = deep_learning_prediction(
                        comment,
                        model_choice
                    )

            if len(scores) != len(LABELS):
                raise ValueError(
                    f"Expected {len(LABELS)} predictions, "
                    f"but received {len(scores)}."
                )

            if not np.all(np.isfinite(scores)):
                raise ValueError("Model returned invalid scores.")

            if np.any(scores < 0) or np.any(scores > 1):
                raise ValueError(
                    "Expected probability scores between 0 and 1."
                )

            # ---------------------------------
            # 13. DISPLAY RESULTS
            # ---------------------------------

            st.subheader("4. Classification Results")

            st.write(f"**Model Used:** {model_choice}")
            st.write(f"**Threshold:** {threshold:.2f}")

            detected = []

            for label, score in zip(LABELS, scores):

                if score >= threshold:
                    detected.append(label)

            if detected:

                st.error(
                    "Detected Categories: "
                    + ", ".join(detected)
                )

            else:

                st.success("No toxic categories detected.")

            st.subheader("Category-wise Confidence Scores")

            for label, score in zip(LABELS, scores):

                col1, col2 = st.columns([3, 1])

                with col1:
                    st.write(label)

                with col2:
                    st.write(f"{score * 100:.2f}%")

                st.progress(
                    float(np.clip(score, 0, 1))
                )

        except FileNotFoundError as e:

            st.error(f"Required file not found: {e}")

        except Exception as e:

            st.error(f"Prediction error: {e}")


# ---------------------------------
# 14. FOOTER
# ---------------------------------

st.divider()

st.caption(
    "Toxic Comment Classification | "
    "Logistic Regression | LSTM | GRU | BiLSTM"
)
