import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping
from data_pipeline import load_and_preprocess_data

DATA_DIR = 'NutriWise_Data' 
train_gen, test_gen = load_and_preprocess_data(DATA_DIR, batch_size=32)

# 2. Build MobileNetV2 Architecture
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False # Freezing base layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x) # Dropout rate from Table 3.2
predictions = Dense(20, activation='softmax')(x) # 20 food classes
model = Model(inputs=base_model.input, outputs=predictions)

# 3. Compile Model (Hyperparameters from Table 3.2)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),2
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# 4. Train Model
print("Starting Model Training Phase..")
early_stop = EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True)
history = model.fit(
    train_gen, 
    epochs=20, 
    validation_data=test_gen, 
    callbacks=[early_stop]
)

# 5. Save the final artifact
model.save('nutrisense_mobilenetv2.keras')
print("Training complete: Model saved successfully as nutrisense_mobilenetv2.keras")