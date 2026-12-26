import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from lime.lime_tabular import LimeTabularExplainer

st.set_page_config(page_title="Network Intrusion Prediction Model", layout="wide")

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        r"C:\Users\sanju\OneDrive\Desktop\Major project\model.keras"
    )
    return model

model = load_model()


def feature_engineering(df):

    df['byte_ratio'] = df['src_bytes'] / (df['dst_bytes'] + 1)
    df['failed_login_rate'] = df['num_failed_logins'] / (df['count'] + 1)
    df['root_to_shell_ratio'] = df['num_root'] / (df['num_shells'] + 1)
    df['srv_error_rate_mean'] = (df['srv_serror_rate'] + df['srv_rerror_rate']) / 2
    df['dst_error_rate_mean'] = (df['dst_host_serror_rate'] + df['dst_host_rerror_rate']) / 2
    df['activity_intensity'] = df['count'] + df['srv_count'] + df['dst_host_count']

    drop_cols = ['land','urgent','num_outbound_cmds','is_host_login','num_access_files','num_file_creations']
    df = df.drop(columns=drop_cols, errors='ignore')

    df.loc[df['outcome'] == "normal", "outcome"] = 'normal'
    df.loc[df['outcome'] != "normal", "outcome"] = 'attack'
    df['outcome'] = df['outcome'].map({"normal": 0, "attack": 1})

    return df


def get_lime_explainer(train_df):

    train_df = train_df.astype(np.float32)

    return LimeTabularExplainer(
        training_data=train_df.values,
        mode="classification",
        feature_names=train_df.columns.tolist(),
        class_names=["Normal", "Attack"]
    )



st.title("Network Intrusion Detection using Explainable AI")
st.write("Upload network traffic logs in CSV format for automated intrusion detection.")

uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file:

    df = pd.read_csv(uploaded_file)
    st.subheader("Uploaded Dataset Preview")
    st.dataframe(df.head())

    df_original = df.copy()

    st.info("Auto-processing features (engineering + cleaning)...")
    df = feature_engineering(df)

    # Separate label if available
    if "outcome" in df.columns:
        y_true = df["outcome"]
        df = df.drop("outcome", axis=1)
    else:
        y_true = None

    df = df.apply(pd.to_numeric, errors='coerce').fillna(0)
    X = df.values.astype(np.float32)

    preds = model.predict(X)
    pred_labels = (preds > 0.3).astype(int)

    df_original["Prediction"] = np.where(pred_labels == 1, "Attack", "Normal")
    df_original["Confidence"] = preds.flatten()

    st.subheader("Prediction Results")
    st.dataframe(df_original)

    st.download_button(
        "⬇ Download Predictions CSV",
        df_original.to_csv(index=False).encode('utf-8'),
        "predictions.csv"
    )

    
    st.subheader("🔍 Explain a Specific Row (LIME)")

    row_id = st.number_input(
        "Enter Row Index to Explain",
        min_value=0,
        max_value=len(df) - 1,
        value=0
    )

    if st.button("Explain Prediction"):

        explainer = get_lime_explainer(df)

        def predict_fn(sample):
            probs = model.predict(sample.astype(np.float32))
            return np.hstack([1 - probs, probs])

        exp = explainer.explain_instance(
            data_row=df.iloc[row_id].values.astype(np.float32),
            predict_fn=predict_fn,
            num_features=10
        )

        lime_html = exp.as_html()
        # lime_html = lime_html.replace("background-color: black;", "background-color: white;")
        # lime_html = lime_html.replace("color: white;", "color: black;")

        st.write("### LIME Explanation")
        st.components.v1.html(lime_html, height=900, scrolling=True)
