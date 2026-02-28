import os

# Get the directory where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))
# Navigate to the project root (Mini_2 directory)
project_root = script_dir if os.path.basename(script_dir) != "dataset" else os.path.dirname(script_dir)

# Construct paths relative to project root
train_images_path = os.path.join(project_root, "dataset", "train", "images")
train_labels_path = os.path.join(project_root, "dataset", "train", "labels")
val_images_path = os.path.join(project_root, "dataset", "val", "images")
val_labels_path = os.path.join(project_root, "dataset", "val", "labels")

print("Train images:", len(os.listdir(train_images_path)))
print("Train labels:", len(os.listdir(train_labels_path)))
print("Val images:", len(os.listdir(val_images_path)))
print("Val labels:", len(os.listdir(val_labels_path)))
