import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# 1. Load your Nutrisense model
model = load_model('nutrisense_mobilenetv2.keras')

# 2. Correct Alphabetical Order (Verify this matches your training folder structure)
class_names = [
    "caesar_salad", "chicken_wings", "club_sandwich", "donuts", "edamame",
    "french_fries", "fried_rice", "grilled_salmon", "hamburger", "hot_dog",
    "ice_cream", "macaroni_and_cheese", "omelette", "pancakes", "pizza",
    "spaghetti_bolognese", "steak", "sushi", "tacos", "waffles"
]

def predict_single_image(img_path):
    # Load and resize to 224x224
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    
    # Expand dimensions for the model (1, 224, 224, 3)
    img_batch = np.expand_dims(img_array, axis=0)
    
    # IMPORTANT: Match this to your training preprocessing!
    # If you used rescale=1./255 in training:
    img_preprocessed = img_batch / 255.0
    
    # OR if you used preprocess_input in training, uncomment the line below:
    # img_preprocessed = preprocess_input(img_batch)

    # Perform prediction
    predictions = model.predict(img_preprocessed)
    
    # Get top result
    score = np.max(predictions)
    class_idx = np.argmax(predictions)
    predicted_label = class_names[class_idx]

    print(f"\n--- Inference Result ---")
    print(f"Image: {img_path}")
    print(f"Predicted Class: {predicted_label}")
    print(f"Confidence: {score:.2%}")
    
    # Print top 3 just to see what the model was thinking
    top_3_indices = np.argsort(predictions[0])[-3:][::-1]
    print("\nTop 3 Possibilities:")
    for i in top_3_indices:
        print(f"- {class_names[i]}: {predictions[0][i]:.2%}")

# Run the test
predict_single_image('/Users/joemwaniki/Desktop/NUTRISENSE/test_images/test_image_15.jpg')
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# 1. Load your Nutrisense model
model = load_model('nutrisense_mobilenetv2.keras')

# 2. Correct Alphabetical Order (Verify this matches your training folder structure)
class_names = [
    "caesar_salad", "chicken_wings", "club_sandwich", "donuts", "edamame",
    "french_fries", "fried_rice", "grilled_salmon", "hamburger", "hot_dog",
    "ice_cream", "macaroni_and_cheese", "omelette", "pancakes", "pizza",
    "spaghetti_bolognese", "steak", "sushi", "tacos", "waffles"
]

def predict_single_image(img_path):
    # Load and resize to 224x224
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    
    # Expand dimensions for the model (1, 224, 224, 3)
    img_batch = np.expand_dims(img_array, axis=0)
    
    # IMPORTANT: Match this to your training preprocessing!
    # If you used rescale=1./255 in training:
    img_preprocessed = img_batch / 255.0
    
    # OR if you used preprocess_input in training, uncomment the line below:
    # img_preprocessed = preprocess_input(img_batch)

    # Perform prediction
    predictions = model.predict(img_preprocessed)
    
    # Get top result
    score = np.max(predictions)
    class_idx = np.argmax(predictions)
    predicted_label = class_names[class_idx]

    print(f"\n--- Inference Result ---")
    print(f"Image: {img_path}")
    print(f"Predicted Class: {predicted_label}")
    print(f"Confidence: {score:.2%}")
    
    # Print top 3 just to see what the model was thinking
    top_3_indices = np.argsort(predictions[0])[-3:][::-1]
    print("\nTop 3 Possibilities:")
    for i in top_3_indices:
        print(f"- {class_names[i]}: {predictions[0][i]:.2%}")

# Run the test
predict_single_image('/Users/joemwaniki/Desktop/NUTRISENSE/test_images/test_image_15.jpg')