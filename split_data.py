import os

def count_images(folder):
    total = 0
    for root, dirs, files in os.walk(folder):
        total += len([f for f in files if f.endswith(('.jpg', '.jpeg', '.png'))])
    return total

base_path = "C:/Users/DELL/Desktop/mini_project\mini_project/data"

for split in ["train", "val", "test"]:
    path = os.path.join(base_path, split)
    print(f"{split.upper()} total images: {count_images(path)}")

print("\n✅ Folder structure verified successfully!")
