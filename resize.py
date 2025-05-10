import os
import cv2
from glob import glob


# MODIFY these directories
SPLIT_DATASET_ROOT_DIR = "dataset_splited"
OUTPUT_RESIZE_DIR = "dataset_resized"

# MODIFY these if you are using other dataset
IMAGE_FILE_EXTENSION = ".jpg"
MASK_FILE_EXTENSION = ".png"

# Resize image size, default is 256
# suggest do not modify it, as the unet_train_final.py only accept 512 input
OUTPUT_IMAGE_SIZE = 512


def resize_image_and_mask(image, mask, out_size=256):
    resized_img  = cv2.resize(image, (out_size, out_size), interpolation=cv2.INTER_CUBIC)
    resized_mask = cv2.resize(mask,  (out_size, out_size), interpolation=cv2.INTER_NEAREST)
    return resized_img, resized_mask

def process_split(split,
                  src_img_dir, src_mask_dir,
                  dst_img_dir, dst_mask_dir,
                  out_size=256):
    os.makedirs(dst_img_dir, exist_ok=True)
    os.makedirs(dst_mask_dir, exist_ok=True)

    for img_path in glob(os.path.join(src_img_dir, '*'+IMAGE_FILE_EXTENSION)):
        fname = os.path.splitext(os.path.basename(img_path))[0]
        mask_path = os.path.join(src_mask_dir, f"{fname}_mask"+MASK_FILE_EXTENSION)
        if not os.path.exists(mask_path):
            print(f"Mask not found for {fname}, skipping")
            continue

        img  = cv2.imread(img_path)
        msk  = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        resized_img, resized_mask = resize_image_and_mask(img, msk, out_size)

        out_img = os.path.join(dst_img_dir, f"{fname}"+IMAGE_FILE_EXTENSION)
        out_mask = os.path.join(dst_mask_dir, f"{fname}_mask"+MASK_FILE_EXTENSION)
        cv2.imwrite(out_img, resized_img)
        cv2.imwrite(out_mask, resized_mask)


if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        process_split(
            split=split,
            src_img_dir = os.path.join(SPLIT_DATASET_ROOT_DIR, split, "images"),
            src_mask_dir= os.path.join(SPLIT_DATASET_ROOT_DIR, split, "masks"),
            dst_img_dir = os.path.join(OUTPUT_RESIZE_DIR, split, "images"),
            dst_mask_dir= os.path.join(OUTPUT_RESIZE_DIR, split, "masks"),
            out_size=OUTPUT_IMAGE_SIZE
        )
    print("All images and masks resized.")