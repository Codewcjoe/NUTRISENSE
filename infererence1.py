import os
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load your MobileNetV2 model
model = load_model('nutrisense_mobilenetv2.keras')

# THE CORRECT NUTRIWISE 20 CLASSES
class_names = [
    "caesar_salad", "chicken_wings", "club_sandwich", "donuts", "edamame",
    "french_fries", "fried_rice", "grilled_salmon", "hamburger", "hot_dog",
    "ice_cream", "macaroni_and_cheese", "omelette", "pancakes", "pizza",
    "spaghetti_bolognese", "steak", "sushi", "tacos", "waffles"
]

def run_nutriwise_blind_test(folder_path):
    results_data = []
    
    # Ensure images are processed in a consistent order
    for img_name in sorted(os.listdir(folder_path)):
        if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            img_path = os.path.join(folder_path, img_name)
            
            # Standard Preprocessing
            img = image.load_img(img_path, target_size=(224, 224))
            img_array = image.img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            # Predict
            preds = model.predict(img_array, verbose=0)
            conf_score = np.max(preds)
            predicted_idx = np.argmax(preds)
            
            # 75% Confidence Logic
            if conf_score >= 0.75:
                prediction = class_names[predicted_idx]
            else:
                prediction = "Rejected (Low Confidence)"
            
            results_data.append([img_name, prediction, f"{conf_score:.2%}", " "])

    # Generate the Verification Table
    df = pd.DataFrame(results_data, columns=['Filename', 'Model Prediction', 'Confidence %', 'Manual Check (Pass/Fail)'])
    
    # Save for your documentation
    df.to_csv('nutriwise_blind_test.csv', index=False)
    print("\n--- NUTRIWISE BLIND TEST RESULTS ---\n")
    print(df.to_string(index=False))

# Run on your test folder
run_nutriwise_blind_test('/Users/joemwaniki/Desktop/NUTRISENSE/test_images')