
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# 1. Loading teh saved .keras model 
model = load_model('nutrisense_mobilenetv2.keras')

# 2. Recreating the Validation Generator without shuffling the images
print("Loading validation data...")
test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.25
)

validation_generator = test_datagen.flow_from_directory(
    'NutriWise_Data', 
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='validation',
    shuffle=False 
)

# 3. Generate Predictions
print("Generating predictions. This may take a moment..")
predictions = model.predict(validation_generator, verbose = 1)
y_pred = np.argmax(predictions, axis=1)
y_true = validation_generator.classes
class_names = list(validation_generator.class_indices.keys())

# 4. Drawing and Saving the Confusion Matrix Plot
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names)
plt.title('NutriWise Validation Confusion Matrix')
plt.ylabel('Actual Meal')
plt.xlabel('Predicted Meal')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
print("\nSuccess! Saved 'confusion_matrix.png' to your project folder.")

# 5.The Classification Report
print("\nClassification Report (Precision, Recall, F1-Score):")
print(classification_report(y_true, y_pred, target_names=class_names))