import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Data representing the mapping of visual attributes to performance metrics
# Attributes are rated on a scale of 1-5 based on visual analysis of the Food-101 subset
data = {
    'Food Class': ['Edamame', 'Spaghetti', 'Fries', 'Pizza', 'Fried Rice', 'Burger', 'Steak', 'Salmon', 'Omelette'],
    'F1_Score': [0.98, 0.90, 0.87, 0.85, 0.82, 0.79, 0.69, 0.65, 0.58],
    'Color_Consistency': [5, 3, 4, 2, 3, 3, 4, 4, 3],
    'Shape_Regularity': [4, 2, 5, 5, 1, 4, 2, 2, 1],
    'Texture_Repetition': [5, 4, 5, 3, 5, 3, 2, 2, 1]
}

df = pd.DataFrame(data)

# Setting up subplots to show multiple correlations
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

attributes = [('Color_Consistency', 'Color Consistency'), 
              ('Shape_Regularity', 'Shape Regularity'), 
              ('Texture_Repetition', 'Texture Repetition')]

# Colors for visual differentiation
colors = ['#27ae60', '#2980b9', '#8e44ad']

for i, (attr, title) in enumerate(attributes):
    axes[i].scatter(df[attr], df['F1_Score'], color=colors[i], s=120, edgecolors='black', alpha=0.8)
    
    # Add a trend line to illustrate the correlation
    z = np.polyfit(df[attr], df['F1_Score'], 1)
    p = np.poly1d(z)
    axes[i].plot(df[attr], p(df[attr]), color=colors[i], linestyle='--', alpha=0.5, label='Correlation Trend')
    
    axes[i].set_title(f'Impact of {title} on F1-Score', fontsize=14)
    axes[i].set_xlabel(f'{title} Rating (1 = Low, 5 = High)', fontsize=10)
    axes[i].set_ylabel('F1-Score', fontsize=10)
    axes[i].set_ylim(0.5, 1.05)
    axes[i].grid(True, linestyle=':', alpha=0.6)
    axes[i].legend(loc='lower right', fontsize=8)
    
    # Annotate points for individual food classes
    for j, txt in enumerate(df['Food Class']):
        axes[i].annotate(txt, (df[attr][j], df['F1_Score'][j]), xytext=(5, 5), textcoords='offset points', fontsize=9, alpha=0.8)

plt.suptitle('Multi-Attribute Correlation Analysis: NutriWise Model Performance', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()