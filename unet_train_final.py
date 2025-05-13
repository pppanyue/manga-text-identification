import os
import time
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import random_split, Dataset, DataLoader
import torchvision.transforms as transforms
from tqdm import tqdm


# MODIFY these directories
SPILT_DATASET_DIR = "dataset_splited"

# modify to change the proportion of the datasets is used
DATASET_PROPORTION = 1

OUTPUT_LOG_FILE = "training.log"

MODEL_NAME = "unet_manga_text_best.pth"


class ImageDataset(Dataset):
    def __init__(self, images_dir, masks_dir, image_transform=None, mask_transform=None):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.image_files = sorted(os.listdir(images_dir))
        self.mask_files = sorted(os.listdir(masks_dir))
        self.image_transform = image_transform
        self.mask_transform = mask_transform

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.images_dir, self.image_files[idx])
        mask_path = os.path.join(self.masks_dir, self.mask_files[idx])
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        # if transforms exist, apply transform to image and mask
        if self.image_transform:
            image = self.image_transform(image)
        if self.mask_transform:
            mask = self.mask_transform(mask)

        return image, mask
    

class DoubleConv(nn.Module):
    """
        Basic components performs two 3x3 convolutions:

        Applies Batch normalization - training stability
        Applies ReLU activation

    """

    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)
    

class Down(nn.Module):
    """
        downsampling (encoder) step in U-Net

        combines:
        Applies MaxPooling (2x2) - reduces spatial dimensions by half.
        Applies DoubleConv

    """

    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)
    

class Up(nn.Module):

    """
        upsampling (decoder) step in U-Net
        
        It uses either:
        bilinear upsampling (resizes), or a transposed convolution (learnable upsampling)

        Then:
        Applies Skip connection (U-Net feature, reuses detailed spatial features from the previous encoder results)
        Applies DoubleConv
    
    """

    def __init__(self, in_channels, out_channels, bilinear=True):
        super(Up, self).__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = nn.functional.pad(x1, [diffX // 2, diffX - diffX // 2,
                                    diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):

    """
        Applies a 1x1 convolution to reduce the number of channels to match the output classes.

    """
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)
    

# U-Net Model Definition
class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=True):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits


class DiceLoss(nn.Module):
    """
        a metric-based loss function
        measure the overlap between prediction and the ground truth.
    """
    def __init__(self, smooth=1):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, preds, targets):
        preds = torch.sigmoid(preds)
        preds = preds.view(-1)
        targets = targets.view(-1)
        intersection = (preds * targets).sum()
        dice = (2. * intersection + self.smooth) / (preds.sum() + targets.sum() + self.smooth)
        return 1 - dice


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for images, masks in tqdm(loader, desc="Training", leave=False):
        images = images.to(device)
        masks = masks.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
    return running_loss / len(loader.dataset)


def eval_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    with torch.no_grad():
        for images, masks in tqdm(loader, desc="Validating", leave=False):
            images = images.to(device)
            masks = masks.to(device)
            outputs = model(images)
            loss = criterion(outputs, masks)
            running_loss += loss.item() * images.size(0)
    return running_loss / len(loader.dataset)



if __name__ == "__main__":
    
    train_img_dir = os.path.join(SPILT_DATASET_DIR, "train/images")
    train_mask_dir = os.path.join(SPILT_DATASET_DIR, "train/masks")
    val_img_dir = os.path.join(SPILT_DATASET_DIR, "val/images")
    val_mask_dir = os.path.join(SPILT_DATASET_DIR, "val/masks")

    # hyperparameters (training parameters)
    epochs = 25
    batch_size = 2
    lr = 1e-4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # image and mask transforms
    img_transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    mask_transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor()
    ])

    train_dataset = ImageDataset(train_img_dir, train_mask_dir, img_transform, mask_transform)
    val_dataset = ImageDataset(val_img_dir, val_mask_dir, img_transform, mask_transform)
    
    # randomly select training data, according to the pre-set proportion
    train_n_total = len(train_dataset)
    train_n_keep  = int(train_n_total * DATASET_PROPORTION)
    train_n_drop  = train_n_total - train_n_keep

    val_n_total = len(val_dataset)
    val_n_keep  = int(val_n_total * DATASET_PROPORTION)
    val_n_drop  = val_n_total - val_n_keep

    filtered_train_dataset, _ = random_split(train_dataset, [train_n_keep, train_n_drop])
    filtered_val_dataset, _ = random_split(val_dataset, [val_n_keep, val_n_drop])
    
    train_loader = DataLoader(filtered_train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(filtered_val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = UNet(n_channels=3, n_classes=1).to(device)
    criterion = DiceLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float('inf')
    for epoch in range(1, epochs+1):
        start_time = time.time()

        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss   = eval_epoch(model, val_loader, criterion, device)
        epoch_time = time.time() - start_time
        dice_score = 1.0 - val_loss

        epoch_log = f"Epoch {epoch}/{epochs} - Train: {train_loss:.4f} - Val: {val_loss:.4f} - Dice: {dice_score:.4f} - {epoch_time:.1f}s"

        print(epoch_log)

        with open(OUTPUT_LOG_FILE, 'a') as log_file:
            log_file.write(epoch_log + '\n')

        # save the best model if the model from current epoch is better
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_NAME)
            print("Save best model")


    print("Training complete.")
