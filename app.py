import streamlit as st
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="VisionText AI",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# --- 2. THEME & STYLING (Professional Dark Theme) ---
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    h1 {
        color: #00d2ff;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        text-align: center;
        font-weight: 700;
    }
    .stButton>button {
        background: linear-gradient(45deg, #00d2ff, #0072ff);
        color: white;
        border: none;
        padding: 10px 24px;
        font-weight: bold;
        border-radius: 8px;
        transition: 0.3s;
        width: 100%;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(0, 210, 255, 0.4);
    }
    </style>
""", unsafe_allow_html=True)

# --- 3. LOAD AI MODEL (Cached so it only runs once) ---
@st.cache_resource
def load_captioning_model():
    # This automatically loads a highly optimized pre-trained image captioning model
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return processor, model

with st.spinner("Initializing AI Core... Please wait..."):
    processor, model = load_captioning_model()

# --- 4. WEBSITE UI ---
st.title("🤖 VisionText AI")
st.write("---")
st.write("Upload an image below, and our deep learning model will analyze the visual features to generate an accurate textual description.")

# File Uploader widget
uploaded_file = st.file_uploader("Select an image file...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Open and display the uploaded image
    image = Image.open(uploaded_file).convert('RGB')
    
    # Create two columns to separate layout nicely
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.image(image, caption="Uploaded Source Image", use_container_width=True)
        
    with col2:
        st.subheader("Analysis Control")
        if st.button("Generate Image Caption"):
            with st.spinner("Analyzing visual features..."):
                # Preprocess the image and convert to tensor numbers (just like your notebook did!)
                inputs = processor(image, return_tensors="pt")
                
                # Use the decoder to generate word tokens
                with torch.no_grad():
                    out = model.generate(**inputs)
                
                # Decode the tokens back into a readable human sentence
                caption = processor.decode(out[0], skip_special_tokens=True)
                
                # Capitalize the first letter for professional presentation
                formatted_caption = caption.capitalize()
                
            st.success("Analysis Complete!")
            st.markdown(f"### **Generated Caption:**\n> {formatted_caption}")