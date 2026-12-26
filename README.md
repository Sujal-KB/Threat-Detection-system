# AI-Powered Threat Detection System Using Machine Learning and Explainable AI

## Overview

This project focuses on developing an AI-powered threat detection system that identifies potential security threats through two different approaches: **network traffic analysis and text classification**. The system integrates Machine Learning, Deep Learning, and Explainable AI (XAI) to detect suspicious activities while providing insights into the factors influencing model predictions.

Unlike traditional threat detection systems that primarily focus on network-level attacks, this project extends threat detection capabilities to textual data, providing a broader approach to identifying potential security threats.

## Key Features

- **Network Threat Detection:** Identifies malicious and normal network traffic using an Artificial Neural Network (ANN).
- **Text-Based Threat Detection:** Uses a text classification model to identify potentially harmful or threatening textual content.
- **Explainable AI (XAI):** Integrates LIME to interpret model predictions and understand the features contributing to threat detection.
- **Feature Analysis:** Analyzes relevant network traffic characteristics to identify suspicious patterns.
- **Prediction Insights:** Provides interpretable results to improve transparency and understanding of AI-based threat detection.

## Machine Learning Models

### 1. Network Threat Detection Model

An Artificial Neural Network (ANN) is developed to classify network traffic into normal and malicious categories. The model is trained using network traffic datasets, including KDD and LUFlow.

Important features include:
- Average Inter-Packet Time (`avg_ipt`)
- Outgoing Bytes (`bytes_out`)
- Traffic Entropy (`entropy`)
- Entropy Difference (`entropy_diff`)
- Connection Duration (`duration`)
- Packet Ratio (`pkt_ratio`)
- Throughput
- Packets per Second (`pkt_per_sec`)
- Bytes per Packet (`bytes_per_pkt`)
- Encoded Protocol (`proto_enc`)

The model achieved approximately **80% accuracy on unseen test data**.

### 2. Text-Based Threat Detection Model

A separate Machine Learning-based text classification model is developed to identify potentially threatening content in textual data. It analyzes text inputs and classifies them based on the patterns learned during training.

This extends the system beyond network-level threat detection by incorporating text-based security analysis.

## Explainable AI (XAI)

Explainability is an important component of this project. To address the black-box nature of machine learning predictions, LIME (Local Interpretable Model-Agnostic Explanations) is integrated to explain individual predictions.

It helps identify the important features influencing network threat predictions and provides insights into the textual patterns contributing to text classification decisions.

## Technologies Used

- **Programming:** Python
- **Machine Learning:** Scikit-learn
- **Deep Learning:** TensorFlow / Keras
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib
- **Explainable AI:** LIME, SHAP
- **Interface:** Streamlit

## Project Objectives

- Develop intelligent threat detection models for both network traffic and textual data.
- Identify suspicious network activities using deep learning.
- Detect potentially harmful content through text classification.
- Improve model transparency using Explainable AI.
- Explore the application of AI and machine learning in cybersecurity.

## Future Enhancements

- Integrate real-time network traffic monitoring.
- Improve detection performance through advanced deep learning techniques.
- Incorporate SHAP for additional model interpretability.
- Develop a unified interactive dashboard for both detection models.
- Extend threat detection capabilities to additional cybersecurity use cases.

## Author

**Your Name**  
Computer Science Engineer | Machine Learning | Deep Learning | Generative AI
