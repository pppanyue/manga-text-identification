# Code Introduction

This folder contains the following files:

> **Note:** Before running each Python file, you may need to modify the constants in the file.

---

### 1. `api_example.py`
The official API examples of `manga109api`.

### 2. `check_cuda.py`
Simple code to help you check CUDA status.

### 3. `create_mask.py`
Creates masks on the Manga109 dataset using `manga109api`.  
If you are training on another dataset, you may need to create your own masking code.

### 4. `split_data.py`
Splits the dataset and masks into train, validation, and test sets.

### 5. `resize.py`
Resizes each image of the dataset and mask to a given square size.  

### 6. `unet_train_final.py`
A CNN U-Net implementation, with training scripts and adjustable training settings.

### 7. `inference.py`
Makes predictions by inputting an image into a trained model from `unet_train_final.py`.

### 8. `unet_manga_text_best.pth`
Trained model that identifies text in manga.  
This is an output from training with `unet_train_final.py`.

### 9. `unet_manga_onomatopoeia_best.pth`
Trained model that identifies onomatopoeia in manga.  
This is an output from training with `unet_train_final.py`.

---

# Instruction

### 1. Download the Manga109 dataset

> **Note:** To train on the Manga109 dataset, you must apply for access permission by filling out the form here:  
> [https://huggingface.co/datasets/hal-utokyo/Manga109](https://huggingface.co/datasets/hal-utokyo/Manga109)

Install the `manga109api` package:

```bash
pip install manga109api
```

Repo for `manga109api`:  
[https://github.com/manga109/manga109api](https://github.com/manga109/manga109api)

---

### 2. Run the following scripts in order:

1. `create_mask.py`
2. `split_data.py`
3. `resize.py`
4. `unet_train_final.py`
5. `inference.py` to test the model
