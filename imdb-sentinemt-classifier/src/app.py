import streamlit as st
from predict import predict

st.title("IMDB SENTIMENT CLASSIFIER")
review = st.text_area("Enter the review")
button = st.button("Predict the sentiment")
if button:
    if not review:
        st.error("Please enter a review")
    else:
        label, prob = predict(review)
        st.write(f"The sentiment is {label} ({prob:.1%})")

