import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from lime.lime_text import LimeTextExplainer
import streamlit.components.v1 as components
import warnings
warnings.filterwarnings('ignore')


@st.cache_resource
def load_models():
    model = load_model(r"C:\Users\sanju\OneDrive\Desktop\Major project\phishing_model.keras")
    tokenizer = joblib.load(r"C:\Users\sanju\OneDrive\Desktop\Major project\tokenizer.pkl")
    return model, tokenizer

model, tokenizer = load_models()


explainer = LimeTextExplainer(class_names=['Safe','Phishing'])

def predict_fn(msg_list):
    seq = tokenizer.texts_to_sequences(msg_list)
    pad = pad_sequences(seq, maxlen=100, padding='pre')
    probs = model.predict(pad)
    return np.hstack([1 - probs, probs])  # shape (n_samples, 2)


st.set_page_config(page_title="Email Phishing Detection")
st.title("✉️ Email Phishing Detection with Explainable AI")
st.write("Enter an email/text message to check if it is Safe or Phishing.")

with st.form("form_input"):
    msg = st.text_area("Text/Message:", placeholder='Enter the text here')
    bt = st.form_submit_button("Detect", type='primary')

    if bt:
        if not msg.strip():
            st.warning("Please enter some text!")
        else:
            with st.spinner("Analysing..."):
                seq = tokenizer.texts_to_sequences([msg])
                pad = pad_sequences(seq, maxlen=100, padding='pre')
                probs = model.predict(pad)
                pred_class = "Phishing" if probs[0][0] > 0.5 else "Safe"
                if probs>0.5:
                    score=probs[0][0]*100
                else:
                    score=(1-probs[0][0])*100
                st.success(f"Predicted Class: **{pred_class}**")
                st.write(f"Confidence Score: {score:.4f}")

            with st.spinner("Generating Explanation..."):
                exp = explainer.explain_instance(
                    msg,
                    predict_fn,
                    num_features=10,
                    labels=[1]
                )

                html = exp.as_html()
                components.html(html, height=450, scrolling=True)
