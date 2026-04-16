import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os


def load_and_preprocess_data(data_dir, batch_size=32):
    
    print("Initializing Phase 2: Data Preprocessing...")
    
    # 1. Image Augmentation and Normalization
    # using MobileNetV2's built in preprocess input to automatically scale pixels to [-1, 1]
    # applying 20-degree rotations, horizontal flips, and zooms
    # using validation_split=0.25 to enforce the 75% Training / 25% Test partitioning
    datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.25 
    )

    # For the test set, we only normalize; we willnot augment the test data
    test_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
        validation_split=0.25
    )

    # 2. Data Partitioning (75% Training Set)
    print("Generating Training Set (75%)...")
    train_generator = datagen.flow_from_directory(
        data_dir,
        target_size=(224, 224), # Resizing images to match MobileNetV2 input requirements
        batch_size=batch_size,
        class_mode='categorical',
        subset='training'
    )

    # 3. Data Partitioning (25% Test Set)
    print("Generating Test Set (25%)")
    test_generator = test_datagen.flow_from_directory(
        data_dir,
        target_size=(224, 224), # Resizing images
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False 
    )

    return train_generator, test_generator

