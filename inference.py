import os
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# 1. Load the frozen Nutrisense model
model = load_model('nutrisense_mobilenetv2.keras')

# THE NUTRISENSE 20 CLASSES
class_names = [
    "caesar_salad", "chicken_wings", "club_sandwich", "donuts", "edamame",
    "french_fries", "fried_rice", "grilled_salmon", "hamburger", "hot_dog",
    "ice_cream", "macaroni_and_cheese", "omelette", "pancakes", "pizza",
    "spaghetti_bolognese", "steak", "sushi", "tacos", "waffles"
]

def run_nutrisense_raw_test(folder_path):
    raw_results = []
    
    # Grab all valid image files and sort them (test_001, test_002, etc.)
    files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    print(f"Starting Nutrisense Inference on {len(files)} images...")

    for img_name in files:
        img_path = os.path.join(folder_path, img_name)
        
        # Preprocessing for MobileNetV2
        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Get raw prediction (no threshold filter)
        preds = model.predict(img_array, verbose=0)
        conf_score = np.max(preds)
        predicted_idx = np.argmax(preds)
        
        # Always take the top result regardless of confidence
        raw_prediction = class_names[predicted_idx]
        
        raw_results.append({
            'Image ID': img_name,
            'Raw Prediction': raw_prediction,
            'Confidence Score': f"{conf_score:.2%}"
        })

    # 2. Generate the Final 20-Row Table
    df = pd.DataFrame(raw_results)
    print("\ NUTRISENSE RAW PREDICTIONS (COMPLETE BATCH)")
    print(df.to_string(index=False))
    
    # Save the results for your manual cross-check
    df.to_csv('nutrisense_raw_inference.csv', index=False)
    print("\nBatch complete. Results saved to 'nutrisense_raw_inference.csv'.")

# Run the script on your folder
run_nutrisense_raw_test('test_images/')