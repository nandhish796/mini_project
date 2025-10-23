# train_currency_model.py
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
import os

# 1️⃣ Paths
base_dir = "C:/Users/DELL/Desktop/mini_project/mini_project/data"
train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "val")

# 2️⃣ Image Data Generator with augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

# 3️⃣ Load pre-trained MobileNetV2 model
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))

# Freeze the convolutional base
base_model.trainable = False

# 4️⃣ Add custom layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(6, activation='softmax')(x)  # 6 classes

model = Model(inputs=base_model.input, outputs=predictions)

# 5️⃣ Compile the model
model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# 6️⃣ Train the model
history = model.fit(
    train_generator,
    epochs=15,
    validation_data=val_generator
)

# 7️⃣ Save the trained model
model.save("C:/Users/DELL/Desktop/mini_project/mini_project/trained_model.h5")
print("Model saved successfully!")
 