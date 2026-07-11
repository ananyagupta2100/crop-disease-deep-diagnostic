import os
import tensorflow as tf
import numpy as np
from PIL import Image
# MAKE SURE THIS IMPORT IS AT THE TOP OF THE FILE
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input

CLASS_NAMES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy",
    "Cherry___Powdery_mildew", "Cherry___healthy",
    "Corn___Common_rust", "Corn___Gray_leaf_spot", "Corn___Northern_Leaf_Blight", "Corn___healthy",
    "Grape___Black_rot", "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites_Two-spotted_spider_mite", "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", "Tomato___healthy"
]

def load_or_create_mock_model():
    model_path = os.path.join(os.getcwd(), "crop_disease_model.keras")
    if os.path.exists(model_path):
        try:
            model = tf.keras.models.load_model(model_path, compile=False)
            return model, False
        except Exception as e:
            print(f"Error loading model: {e}")
            
    # Mock model instantiation if weights are missing
    input_shape = (None, 224, 224, 3)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(224, 224, 3)),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(len(CLASS_NAMES), activation='softmax')
    ])
    model.build(input_shape)
    return model, True

def predict_crop_disease(image, model):
    image = image.convert('RGB')
    img = image.resize((224, 224))
    
    img_array = np.array(img)
    img_array = img_array[:, :, :3] 
    
    # This replaces the old "img_array / 255.0" line
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    
    predictions = model.predict(img_array)[0]
    best_index = np.argmax(predictions)
    
    return CLASS_NAMES[best_index], float(predictions[best_index]) * 100
