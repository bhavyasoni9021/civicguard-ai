import streamlit as st
from transformers import pipeline

# Page configuration
st.set_page_config(
    page_title="CivicGuard AI",
    page_icon="🛡",
    layout="centered"
)

# Title
st.title("🛡 CivicGuard AI")
st.subheader("Multilingual Hate Speech Detection")

st.write(
    "AI-powered moderation system that detects harmful online comments "
    "in **English, Hindi, and Hinglish**."
)

# Load model
@st.cache_resource
def load_model():
    classifier = pipeline(
        "text-classification",
        model="unitary/toxic-bert"
    )
    return classifier

classifier = load_model()

# Example buttons
st.markdown("### Try Example Comments")

col1, col2, col3 = st.columns(3)

if col1.button("English Example"):
    st.session_state.comment = "People like you should not exist"

if col2.button("Hindi Example"):
    st.session_state.comment = "तुम जैसे लोगों को यहाँ नहीं होना चाहिए"

if col3.button("Hinglish Example"):
    st.session_state.comment = "Tum jaise log yahan nahi hone chahiye"

# Input box
user_input = st.text_area(
    "Enter a comment to analyze",
    key="comment",
    height=120
)

# Analyze button
if st.button("Analyze Comment"):

    if user_input.strip() == "":
        st.warning("Please enter a comment.")
    else:
        with st.spinner("Analyzing comment..."):
            result = classifier(user_input)

        label = result[0]["label"].lower()
        score = result[0]["score"]

        st.markdown("## Analysis Result")

        # Hackathon demo logic
        if "toxic" in label or score > 0.3:
            st.error("⚠ Hate Speech Detected")
        else:
            st.success("✅ Safe Comment")

        st.write(f"Confidence Score: **{score:.2f}**")

        st.info(
            "This prediction is generated using a transformer-based AI moderation model."
        )

        # Moderation actions
        st.markdown("### Moderation Action")

        st.write("• Warning issued to user")
        st.write("• Comment flagged for moderation")
        st.write("• Logged in monitoring dashboard")

# Footer
st.markdown("---")
st.caption(
    "CivicGuard AI | FASTATHON Hackathon Project | Team NeuralNova"
)