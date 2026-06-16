import streamlit as st
import pandas as pd
import joblib

model = joblib.load("best_bean_model.pkl")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("encoder.pkl")

st.title("Dry Bean Type Classifier")

features = []

feature_names = [
    "Area",
    "Perimeter",
    "MajorAxisLength",
    "MinorAxisLength",
    "AspectRation",
    "Eccentricity",
    "ConvexArea",
    "EquivDiameter",
    "Extent",
    "Solidity",
    "roundness",
    "Compactness",
    "ShapeFactor1",
    "ShapeFactor2",
    "ShapeFactor3",
    "ShapeFactor4"
]

for feature in feature_names:
    value = st.number_input(feature)
    features.append(value)

if st.button("Predict"):

    sample = pd.DataFrame(
        [features],
        columns=feature_names
    )

    sample_scaled = scaler.transform(sample)

    prediction = model.predict(sample_scaled)

    bean_type = encoder.inverse_transform(prediction)

    st.success(
        f"Predicted Bean Type: {bean_type[0]}"
    )
