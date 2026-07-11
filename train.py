import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
# Import the model from applications, and the preprocessing tool from its specific folder
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

# Configuration Parameters
DATA_DIR = r"A:\New Plant Diseases Dataset(Augmented)\train"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

print("🔄 Initializing dataset generator arrays...")
# This uses the correct preprocessing function matching our application
train_datagen = ImageDataGenerator(preprocessing_function=preprocess_input, validation_split=0.2)

train_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

print("🏗️ Loading MobileNetV3 Backbone (Unfrozen)...")
# This cleanly references the direct class import now!
base_model = MobileNetV3Small(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = True 

x = GlobalAveragePooling2D()(base_model.output)
outputs = Dense(train_generator.num_classes, activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("🚀 Starting training process...")
model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS
)

print("💾 Saving network layer parameters...")
model.save('crop_disease_model.keras')
print("🎉 Success! 'crop_disease_model.keras' has been saved in your project folder.")