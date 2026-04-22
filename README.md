NutriSense: AUTOMATED FOOD RECOGNITION AND NUTRITIONAL ANALYSIS USING COMPUTER VISION

The NutriSense prototype offers a streamlined, automated approach to dietary tracking by combining a neural network based 
      MobileNetV2 image classifier with deterministic nutritional mapping and a responsive Streamlit web interface.

For Full Technical Report:(Request for access @cjnganga23@gmail.com)


#Key Features
> High Accuracy Classification: Utilizes a custom-trained MobileNetV2 architecture achieving a 78% overall accuracy, with peak classification reaching an F1-score of 0.98 across a 20class prepared meal dataset.
>Automated Nutritional Mapping: Maps predicted food classes to underlying macronutrients (Calories, Protein, Carbs, Fat) via a deterministic JSON database.
>Streamlit Interface:Provides a user friendly web application for real time dietary assessment.
>Performance Analytics:Includes scripts to generate confusion matrices and evaluate

Dataset:

This project utilizes a subset of the Food-101 dataset to train the MobileNetV2 classifier. 
Because the dataset is large, it is not included in this repository.
download the dataset Here: https://www.kaggle.com/datasets/dansbecker/food-101


Installation & Setup

1. Clone the repository:git clone https://github.com/Codewcjoe/NUTRISENSE.git
   
2. install dependencies:
   Install python
   Then install the required packages(streamlit, tensorflow, Pillow, pandas, numpy, matplotlib, seaborn.
     
3.Run the Application:
  Launch the Streamlit interface locally: streamlit run app.py

AI use disclosure
some parts of the code were augmented and also some debugging was done with AI technologies
