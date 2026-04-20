import streamlit as st
import pickle

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Title
st.title("💬 ML Comment Analyzer")

st.write("Enter a comment to analyze sentiment")

# Input box
text = st.text_area("Enter your comment:")

# Button
if st.button("Analyze"):

    if text.strip() == "":
        st.warning("Please enter some text")
    else:
        # Transform text
        text_vec = vectorizer.transform([text])

        # Predict
        prediction = model.predict(text_vec)[0]

        # Show result
        if prediction == "positive":
            st.success("😊 Positive Comment")
        else:
            st.error("😡 Negative Comment")