from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Paths to your folders
train_dir = "C:/Users/DELL/Desktop/mini_project/mini_project/data/train"
val_dir   = "C:/Users/DELL/Desktop/mini_project/mini_project/data/val"

# Training generator with augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,             # normalize pixel values to 0-1
    rotation_range=20,           # randomly rotate images
    width_shift_range=0.2,       # horizontal shift
    height_shift_range=0.2,      # vertical shift
    zoom_range=0.2,              # zoom in/out
    horizontal_flip=True,        # flip horizontally
    brightness_range=[0.7,1.3],  # adjust brightness
    fill_mode='nearest'
)

# Validation generator (only normalization)
val_datagen = ImageDataGenerator(rescale=1./255)

# Load training images
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224,224),   # resize all images
    batch_size=32,
    class_mode='categorical' # for multi-class classification
)

# Load validation images
val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical'
)

print("Preprocessing and augmentation setup complete!")
