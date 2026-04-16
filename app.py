import streamlit as st
import numpy as np
import json
from PIL import Image
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# 1. System Setup & Caching
@st.cache_resource
def load_nutri_model():
    return load_model('nutrisense_mobilenetv2.keras')

@st.cache_data
def load_database():
    with open('nutrition_data.json', 'r') as file:
        return json.load(file)

model = load_nutri_model()
db = load_database()

classes = sorted([
    "caesar_salad", "chicken_wings", "club_sandwich", "donuts", "edamame",
    "french_fries", "fried_rice", "grilled_salmon", "hamburger", "hot_dog",
    "ice_cream", "macaroni_and_cheese", "omelette", "pancakes", "pizza",
    "spaghetti_bolognese", "steak", "sushi", "tacos", "waffles"
])

#  2. Algorithmic Logic
def calculate_health_score(macros):
    raw_score = 70 + (macros['protein'] * 0.5) + (macros['fiber'] * 1.5) \
                - (macros['sugar'] * 1.0) - (macros['saturated_fat'] * 1.5) \
                - (macros['sodium'] * 0.02)
    return max(0, min(100, round(raw_score)))

def preprocess_uploaded_image(upload):
    img = Image.open(upload).convert('RGB')
    img = img.resize((224, 224))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    return preprocess_input(img_array)

# 3. Streamlit User Interface
st.set_page_config(page_title="NutriWise Vision", layout="centered")

st.title("NutriWise")
st.write("Upload an image of your meal to know its nutritional profile.")

# File Uploader
uploaded_file = st.file_uploader("Choose a food image..", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    st.image(uploaded_file, caption='Uploaded Image', use_container_width=True)
    
    if st.button("Analyze Meal"):
        with st.spinner("Analyzing visual features..."):
            
            # Predict
            processed_img = preprocess_uploaded_image(uploaded_file)
            predictions = model.predict(processed_img)
            confidence = np.max(predictions) * 100
            predicted_class = classes[np.argmax(predictions)]
            
            st.divider()
            
            # 4. Fallback Validation Check
            if confidence < 75.0:
                st.error("Low Confidence Warning")
                st.warning(f"Confidence score: {confidence:.2f}%. This image does not strongly match our 20 trained meal categories.")
                st.info("Action: Please manually search the USDA database to ensure accurate dietary logging.")
            else:
                # 5. Display Successful Results
                st.success(f"Prediction: {predicted_class.replace('_', ' ').title()}")
                
                macros = db.get(predicted_class)
                if macros:
                    health_score = calculate_health_score(macros)
                    
                    # Display metrics beautifully in columns
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Confidence", f"{confidence:.1f}%")
                    col2.metric("Health Score", f"{health_score} / 100")
                    col3.metric("Calories", f"{macros['calories']} kcal")
                    
                    st.subheader("Macronutrient Breakdown")
                    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
                    m_col1.metric("Protein", f"{macros['protein']}g")
                    m_col2.metric("Sat. Fat", f"{macros['saturated_fat']}g")
                    m_col3.metric("Sugar", f"{macros['sugar']}g")
                    m_col4.metric("Sodium", f"{macros['sodium']}mg")
                else:
                    st.error("Error: Nutritional data not found in the database.")

