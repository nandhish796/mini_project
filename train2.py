import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# --------------------------
# Paths
# --------------------------
base_path = "C:/Users/DELL/Desktop/mini_project/mini_project/data"  # Update with your dataset path
train_dir = os.path.join(base_path, "train")
val_dir = os.path.join(base_path, "val")

# --------------------------
# Image parameters
# --------------------------
img_height, img_width = 224, 224  # MobileNetV2 standard input
batch_size = 32
num_classes = 6

# --------------------------
# Data augmentation
# --------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8,1.2]
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical'
)

# --------------------------
# Load base model (MobileNetV2)
# --------------------------
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(img_height, img_width, 3))

# Freeze all layers initially
for layer in base_model.layers:
    layer.trainable = False

# --------------------------
# Add custom layers
# --------------------------
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)  # helps reduce overfitting
predictions = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# --------------------------
# Compile model
# --------------------------
model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# --------------------------
# Class weights (optional, boost weaker classes)
# --------------------------
# Adjust numbers based on confusion matrix
class_weights = {0: 1, 1: 1.2, 2: 1, 3: 1, 4: 1.3, 5: 1}  

# --------------------------
# Callbacks
# --------------------------
checkpoint = ModelCheckpoint('train_model2.h5', monitor='val_accuracy', save_best_only=True, mode='max', verbose=1)
earlystop = EarlyStopping(monitor='val_accuracy', patience=7, restore_best_weights=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)

callbacks_list = [checkpoint, earlystop, reduce_lr]

# --------------------------
# Train model (initial phase)
# --------------------------
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=15,
    class_weight=class_weights,
    callbacks=callbacks_list
)

# --------------------------
# Fine-tune last layers
# --------------------------
for layer in base_model.layers[-20:]:  # unfreeze last 20 layers
    layer.trainable = True

model.compile(optimizer=Adam(learning_rate=0.00001),  # lower LR for fine-tuning
              loss='categorical_crossentropy',
              metrics=['accuracy'])

history_finetune = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=15,
    class_weight=class_weights,
    callbacks=callbacks_list
)

print("Training completed. Best model saved as 'best_model.h5'.")
