import streamlit as st
import pandas as pd
from PIL import Image
from transformers import pipeline, Blip2Processor, Blip2ForConditionalGeneration
import os
import torch

dataBaseFile = "database.csv"
CANDIDATE_LABELS = ["nature", "technology", "people", "animals", "food", "art", "sports"]

device = "cuda" if torch.cuda.is_available() else "cpu"

@st.cache_resource
def loadCaptioningModel():
    processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
    model = Blip2ForConditionalGeneration.from_pretrained("Salesforce/blip2-opt-2.7b")
    model.to(device)
    return model, processor

@st.cache_resource
def loadClassificationPipeline():
    Classifier = pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")
    return Classifier

captionModel, captionProcessor = loadCaptioningModel()
textClassifier = loadClassificationPipeline()

def updateDatabase(text: str, classification: str):
    newEntry = pd.DataFrame([{"Input_text": text, "classification": classification}])

    if not os.path.exists(dataBaseFile):
        newEntry.to_csv(dataBaseFile, index=False)
    else:
        newEntry.to_csv(dataBaseFile, mode='a', header=False, index=False)

st.set_page_config(page_title="Content analyzer", layout="wide")

st.title("AI Model Analyzer")
st.markdown("Analyze images and text, with all results saved automatically.")

st.sidebar.header("Data history")
if st.sidebar.button("Show all stored data"):
    if os.path.exists(dataBaseFile):
        df = pd.read_csv(dataBaseFile)
        st.sidebar.dataframe(df)
    else:
        st.sidebar.info("The database is empty. Try again")

tab1, tab2 = st.tabs(["Image captioning and classification", "Text-Only classification"])

with tab1:
    st.header("Analyzing an image")
    uploadedFile = st.file_uploader(
        "Upload an image: ",
        type=["png", "jpg", "jpeg"]
    )
    if uploadedFile:
        col1, col2 = st.columns(2)
        image = Image.open(uploadedFile).convert("RGB")

        with col1:
            st.image(image, caption="Your uploaded image", use_column_width=True)

        with col2:
            with st.spinner("Generating caption and classifying..."):
                inputs = captionProcessor(images=image, return_tensors="pt").to(device)
                generated_ids = captionModel.generate(**inputs, max_new_tokens=50)
                caption = captionProcessor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

                st.markdown("#### The generated Caption:")
                st.success(f'"{caption}"')

                result = textClassifier(caption, candidate_labels=CANDIDATE_LABELS)
                topClass = result['labels'][0]

                st.markdown("#### Content Classification:")
                st.info(f"**Category:** {topClass}")

                updateDatabase(caption, topClass)
                st.toast("Analysis completed and saved!")

with tab2:
    st.header("Classify Text")
    user_text = st.text_area("Enter text here:", height=150, placeholder="e.g., A programmer writing code on a laptop.")

    if st.button("Classify Text"):
        if user_text:
            with st.spinner("Classifying text..."):
                result = textClassifier(user_text, candidate_labels=CANDIDATE_LABELS)
                top_class = result['labels'][0]

                st.markdown("#### Classification Result:")
                st.info(f"**Category:** {top_class}")

                updateDatabase(user_text, top_class)
                st.toast("Analysis saved to database!")
        else:
            st.warning("Please enter some text to classify.")