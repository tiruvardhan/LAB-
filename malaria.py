import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# --- 1. Data Loading and Preprocessing ---

# Define paths and parameters (same as before)
data_dir = 'cell_images'
categories = ['Parasitized', 'Uninfected']
img_size = 64

# Lists to store our data and labels
data = []
labels = []

print("Loading and preprocessing data...")

for category in categories:
    path = os.path.join(data_dir, category)
    class_num = categories.index(category)
    
    for img_name in os.listdir(path):
        try:
            img_path = os.path.join(path, img_name)
            img_array = cv2.imread(img_path)
            resized_array = cv2.resize(img_array, (img_size, img_size))
            
            data.append(resized_array)
            labels.append(class_num)
        except Exception as e:
            print(f"Error reading image {img_name}: {e}")

# Convert to numpy arrays
data = np.array(data)
labels = np.array(labels)

# Normalize the image data
data = data / 255.0

# !! --- KEY CHANGE: FLATTEN THE IMAGES --- !!
# We convert each 64x64x3 image into a single row of 12288 pixels (64*64*3).
# This is how traditional ML models see the image data.
n_samples = len(data)
data = data.reshape(n_samples, -1)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42, stratify=labels)

print(f"Data loaded. Training shape: {X_train.shape}, Testing shape: {X_test.shape}")


# --- 2. Building and Training the Model ---

print("Building and training the Logistic Regression model...")

# Create the model. We increase max_iter to ensure it converges.
model = LogisticRegression(max_iter=1000)

# Train the model on the training data
model.fit(X_train, y_train)


# --- 3. Evaluating the Model ---

print("Evaluating the model...")

# Make predictions on the test set
y_pred = model.predict(X_test)

# Calculate and print the accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

# Print a detailed classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=categories))


# --- 4. Making a Prediction on a New Image ---

def predict_image(image_path):
    try:
        # Load and preprocess the image just like the training data
        img_array = cv2.imread(image_path)
        resized_array = cv2.resize(img_array, (img_size, img_size))
        normalized_array = resized_array / 255.0
        
        # Flatten the image to match the model's input shape
        input_data = normalized_array.reshape(1, -1)
        
        # Make the prediction
        prediction = model.predict(input_data)[0]
        
        # Interpret the result
        result = categories[prediction]
        
        print(f"\nPrediction for {os.path.basename(image_path)}: {result}")
            
    except Exception as e:
        print(f"Could not process image {image_path}. Error: {e}")

# Example Usage:
sample_parasitized_image = 'cell_images/Parasitized/C39P4thinF_original_IMG_20150622_111206_cell_113.png'
sample_uninfected_image = 'cell_images/Uninfected/C1_thinF_IMG_20150604_104722_cell_114.png'

predict_image(sample_parasitized_image)
predict_image(sample_uninfected_image)