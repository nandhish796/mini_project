import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# Paths
model_path = "C:/Users/DELL/Desktop/mini_project/mini_project/train_model3.h5"
test_dir = "C:/Users/DELL/Desktop/mini_project/mini_project/data/test"

# Load model
model = load_model(model_path, compile=False)

# Compile model
model.compile(optimizer=Adam(), loss='categorical_crossentropy', metrics=['accuracy'])

# Test data generator
test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(224, 224),   # Same size used in training
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

# Evaluate
loss, accuracy = model.evaluate(test_generator)
print("Test Accuracy:", accuracy)

# Predictions
preds = model.predict(test_generator)
y_pred = np.argmax(preds, axis=1)
y_true = test_generator.classes

# Classification report
print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=list(test_generator.class_indices.keys())))

# Confusion matrix
print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))
