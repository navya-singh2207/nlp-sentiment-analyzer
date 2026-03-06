import streamlit as st
import pickle

# Page configuration
st.set_page_config(
    page_title="NLP Sentiment Analyzer",
    page_icon="🤖",
    layout="centered"
)

# Load trained model
model = pickle.load(open("model/model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

# Custom CSS for UI
st.markdown("""
<style>
.big-title {
    text-align: center;
    font-size:40px;
    font-weight:bold;
}
.sub-text {
    text-align: center;
    font-size:18px;
    color:gray;
}
.result-box {
    text-align:center;
    font-size:24px;
    font-weight:bold;
    padding:10px;
    border-radius:10px;
}
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<p class="big-title">🤖 NLP Sentiment Analyzer</p>', unsafe_allow_html=True)

st.markdown(
'<p class="sub-text">Enter a sentence and the AI model will predict whether it is Positive or Negative.</p>',
unsafe_allow_html=True
)

st.write("")

# Center input box
col1, col2, col3 = st.columns([1,2,1])

with col2:
    text = st.text_input("Enter your sentence")

st.write("")

# Button center
col1, col2, col3 = st.columns([1,1,1])

with col2:
    predict = st.button("🔍 Predict Sentiment")

# Prediction
if predict:

    if text.strip() == "":
        st.warning("⚠️ Please enter some text")
    else:
        vector = vectorizer.transform([text])
        pred = model.predict(vector)

        if pred[0] == 1:
            st.success("✅ Positive Sentence")
        else:
            st.error("❌ Negative Sentence")

st.write("")
st.write("---")
st.caption("Built with ❤️ using Python, NLP and Streamlit")