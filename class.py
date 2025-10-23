from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(rescale=1./255)
train_gen = datagen.flow_from_directory(
    "data/train",  # adjust path
    target_size=(224, 224),  # same as used in training
    class_mode="categorical"
)
print(train_gen.class_indices)
