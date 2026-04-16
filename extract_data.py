import os
import shutil

core_20_classes = [
    "hamburger", "pizza", "french_fries", "steak", "donuts",
    "hot_dog", "ice_cream", "spaghetti_bolognese", "fried_rice", "club_sandwich",
    "omelette", "chicken_wings", "grilled_salmon", "edamame", "macaroni_and_cheese",
    "pancakes", "sushi", "tacos", "waffles", "caesar_salad"
]

source_directory = "food-101/food-101/images"
destination_directory = "NutriWise_Data"

os.makedirs(destination_directory, exist_ok=True)
for food_class in core_20_classes:
    src_path = os.path.join(source_directory, food_class)
    if os.path.exists(src_path):
        shutil.copytree(src_path, os.path.join(destination_directory, food_class), dirs_exist_ok=True)