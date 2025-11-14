import os
import shutil
import random
from glob import glob
from PIL import Image
import numpy as np
import albumentations as A

script_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(script_dir, "../dataset"))
output_dir = os.path.join(script_dir, "household_dataset")
os.makedirs(output_dir, exist_ok=True)

splits = ["train", "val", "test"]
for split in splits:
    for cls in os.listdir(base_dir):
        os.makedirs(os.path.join(output_dir, split, cls), exist_ok=True)

train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15

image_extensions = ("*.jpg", "*.jpeg", "*.png")

aug_transform = A.Compose([
    A.MotionBlur(p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.GaussNoise(p=0.3),
    A.RandomShadow(p=0.3),
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=15, p=0.5),
])

def augment_image(img_path, save_path):
    img = np.array(Image.open(img_path))
    augmented = aug_transform(image=img)['image']
    Image.fromarray(augmented).save(save_path)

for cls in os.listdir(base_dir):
    cls_path = os.path.join(base_dir, cls)
    if not os.path.isdir(cls_path):
        continue

    files = []
    for ext in image_extensions:
        files.extend(glob(os.path.join(cls_path, ext)))

    if len(files) == 0:
        print(f"No images found for {cls}")
        continue

    random.shuffle(files)
    n_total = len(files)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_files = files[:n_train]
    val_files = files[n_train:n_train + n_val]
    test_files = files[n_train + n_val:]

    print(f"{cls}: {len(train_files)} train, {len(val_files)} val, {len(test_files)} test")

    for split, split_files in zip(["train", "val", "test"], [train_files, val_files, test_files]):
        for i, src in enumerate(split_files):
            dst = os.path.join(output_dir, split, cls, f"{cls}_{i+1}.jpg")
            shutil.copy2(src, dst)

            if split == "train":
                aug_path = os.path.join(output_dir, split, cls, f"aug_{cls}_{i+1}.jpg")
                augment_image(dst, aug_path)
