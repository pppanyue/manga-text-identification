"""
This program will split the dataset and mask into the directory tree below:

# dataset_splited/
# ├── train/
# │   ├── images/
# │   │   ├── train_00000.jpg
# │   │   ├── train_00001.jpg
# │   │   ├── train_00002.jpg
# │   ├── masks/
# │   │   ├── train_00000_mask.png
# │   │   ├── train_00001_mask.png
# │   │   ├── train_00002_mask.png
# ├── val/
# │   ├── images/
# │   │   ├── val_00000.jpg
# │   │   ├── val_00001.jpg
# │   ├── masks/
# │   │   ├── val_00000_mask.png
# │   │   ├── val_00001_mask.png
# ├── test/
# │   ├── images/
# │   │   ├── test_00000.jpg
# │   │   ├── test_00001.jpg
# │   ├── masks/
# │   │   ├── test_00000_mask.png
# │   │   ├── test_00001_mask.png

"""


import os
import shutil
import random


# MODIFY these directories
IMAGE_ROOT_DIR = "Manga109_released_2023_12_07/images"
MASK_ROOT_DIR = "masks/text"
# MASK_ROOT_DIR = "masks/onomatopoeia"
OUTPUT_SPLIT_DIR = "dataset_splited"

# Ratios
TRAIN_RATIO = 0.7
VAL_RATIO = 0.2
TEST_RATIO = 0.1

# MODIFY these if you are using other dataset
IMAGE_FILE_EXTENSION = ".jpg"
MASK_FILE_EXTENSION = ".png"

if __name__ == "__main__":

    assert abs((TRAIN_RATIO + VAL_RATIO + TEST_RATIO) - 1.0) < 1e-6
    random.seed(42)

    # get image-mask pairs
    pairs = []
    for class_name in os.listdir(IMAGE_ROOT_DIR):
        img_class_dir = os.path.join(IMAGE_ROOT_DIR, class_name)
        mask_class_dir = os.path.join(MASK_ROOT_DIR, class_name)

        for file in os.listdir(img_class_dir):
            if "_mask" in file or not file.endswith(IMAGE_FILE_EXTENSION):
                continue
            base = os.path.splitext(file)[0]
            img_path = os.path.join(img_class_dir, base + IMAGE_FILE_EXTENSION)
            mask_path = os.path.join(mask_class_dir, base + "_mask" + MASK_FILE_EXTENSION)

            if os.path.exists(img_path) and os.path.exists(mask_path):
                pairs.append((img_path, mask_path))


    # shuffle the pairs
    random.shuffle(pairs)
    n = len(pairs)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    split_data = {
        "train": pairs[:n_train],
        "val": pairs[n_train:n_train + n_val],
        "test": pairs[n_train + n_val:]
    }


    for split, items in split_data.items():
        img_dir = os.path.join(OUTPUT_SPLIT_DIR, split, "images")
        mask_dir = os.path.join(OUTPUT_SPLIT_DIR, split, "masks")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)

        for i, (img_path, mask_path) in enumerate(items):
            img_name = f"{split}_{i:05d}" + IMAGE_FILE_EXTENSION
            mask_name = f"{split}_{i:05d}_mask" + MASK_FILE_EXTENSION

            shutil.copy(img_path, os.path.join(img_dir, img_name))
            shutil.copy(mask_path, os.path.join(mask_dir, mask_name))


    print("Dataset and mask splitted.")
