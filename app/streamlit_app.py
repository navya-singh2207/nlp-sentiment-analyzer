import streamlit as st
import pickle

# page config
st.set_page_config(
    page_title="AI Sentiment Analyzer",
    page_icon="🤖",
    layout="centered"
)

# ---------- CUSTOM CSS ----------
st.markdown("""
<style>

.stApp {
background: linear-gradient(135deg,#141E30,#243B55);
color:white;
}

.title {
text-align:center;
font-size:40px;
font-weight:700;
margin-bottom:10px;
}

.subtitle {
text-align:center;
font-size:18px;
color:#cbd5e1;
margin-bottom:40px;
}

.result-positive{
background:linear-gradient(90deg,#11998e,#38ef7d);
padding:20px;
border-radius:12px;
text-align:center;
font-size:22px;
font-weight:bold;
}

.result-negative{
background:linear-gradient(90deg,#ff416c,#ff4b2b);
padding:20px;
border-radius:12px;
text-align:center;
font-size:22px;
font-weight:bold;
}

.stTextInput>div>div>input{
background:#1f2937;
color:white;
border-radius:10px;
padding:12px;
}

.stButton>button{
background:linear-gradient(90deg,#667eea,#764ba2);
color:white;
border-radius:10px;
height:45px;
width:230px;
font-size:16px;
font-weight:bold;
}

.stButton>button:hover{
background:linear-gradient(90deg,#ff512f,#dd2476);
}

.footer{
text-align:center;
margin-top:50px;
color:#9ca3af;
}

</style>
""", unsafe_allow_html=True)


# ---------- LOAD MODEL ----------
model = pickle.load(open("model/model.pkl","rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl","rb"))

# ---------- TITLE ----------
st.markdown('<div class="title">🤖 AI Sentiment Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Analyze the sentiment of any sentence using Natural Language Processing</div>', unsafe_allow_html=True)


# ---------- INPUT ----------
text = st.text_input("Enter your sentence")

# ---------- BUTTON ----------
if st.button("🔍 Analyze Sentiment"):

    if text.strip() == "":
        st.warning("Please enter a sentence")

    else:
        vector = vectorizer.transform([text])
        prediction = model.predict(vector)

        if prediction[0] == 1:
            st.markdown('<div class="result-positive">✅ Positive Sentiment</div>', unsafe_allow_html=True)

        else:
            st.markdown('<div class="result-negative">❌ Negative Sentiment</div>', unsafe_allow_html=True)


# ---------- FOOTER ----------
st.markdown('<div class="footer">Built with ❤️ using Python, NLP & Streamlit</div>', unsafe_allow_html=True)