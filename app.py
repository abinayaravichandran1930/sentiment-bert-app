import streamlit as st
from transformers import pipeline
from PIL import Image

# Load a multi-class sentiment analysis model
sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment"
)
label_mapping = {
    "LABEL_0": "NEGATIVE",
    "LABEL_1": "NEUTRAL",
    "LABEL_2": "POSITIVE"
}

st.set_page_config(
    page_title="BERT Sentiment Analyzer",
    page_icon="🤖",
    layout="centered",
)
st.markdown("<h1 style='text-align: center; color: #4B0082;'>BERT Sentiment Analyzer</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #555;'>Enter your text below to analyze sentiment using BERT!</p>", unsafe_allow_html=True)
st.write("---")
user_input = st.text_area("Enter text here:", height=150)
if st.button("Analyze Sentiment"):
    if user_input.strip() != "":
        result = sentiment_analyzer(user_input)[0]
        label = label_mapping[result['label']]
        score = result['score']

        # Color-coded sentiment
        if label == "POSITIVE":
            color = "#00FF00"  # green
        elif label == "NEGATIVE":
            color = "#FF4500"  # red
        else:
            color = "#FFD700"  # yellow for neutral

        # Display result
        st.markdown(f"<h3 style='text-align: center; color: {color};'>Sentiment: {label}</h3>", unsafe_allow_html=True)
        st.progress(score)
        st.write(f"Confidence Score: {score:.2f}")
    else:
        st.warning("Please enter some text to analyze!")

