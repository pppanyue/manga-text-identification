
import os
import torch
from PIL import Image, ImageDraw
import numpy as np
import cv2
import torchvision.transforms as transforms
from unet_train_final import UNet

# configurations
IMAGE_PATH = 'test_00609.jpg'
# IMAGE_PATH = 'outputs/test_00609_predict.png'
OUTPUT_DIR = 'outputs'
MODEL_PATH = 'unet_manga_text_best.pth'
# MODEL_PATH = 'unet_manga_onomatopoeia_best.pth'
THRESHOLD = 0.8 # cutoff value used to convert the model's output probabilities into a binary mask
FILTER_THRESHOLD_AREA = 50 # filter the mask that below the area
OVERLAY_COLOR = (0, 255, 0, 120) # text mask RGBA color
# OVERLAY_COLOR = (0, 0, 255, 120) # onomatopoeia mask RGBA color


base_name = os.path.splitext(os.path.basename(IMAGE_PATH))[0]
mask_output_path = os.path.join(OUTPUT_DIR, f"{base_name}_mask.png")
predict_output_path = os.path.join(OUTPUT_DIR, f"{base_name}_predict.png")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# input size of the model
IMG_SIZE = (512, 512)

preprocess = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

def load_model(model_path, device):
    model = UNet(n_channels=3, n_classes=1).to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def test_image(model, image_path, mask_output_path, predict_output_path, threshold, overlay_color):
    """
        save resized mask and draw bounding boxes on original image.

    """

    orig_img = Image.open(image_path).convert('RGB')
    orig_w, orig_h = orig_img.size

    img_resized = orig_img.resize(IMG_SIZE)
    inp = preprocess(img_resized).unsqueeze(0).to(device)

    # forward pass of model
    with torch.no_grad():
        logits = model(inp)
        probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
        mask_pred = (probs > threshold).astype(np.uint8) * 255
        mask_img = Image.fromarray(mask_pred, mode='L')

    # save mask at model resolution
    os.makedirs(os.path.dirname(mask_output_path), exist_ok=True)
    mask_img.save(mask_output_path)

    # resize mask to original image size
    mask_orig = mask_img.resize((orig_w, orig_h), resample=Image.NEAREST)
    mask_np  = np.array(mask_orig)

    # get contours
    contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # create RGBA overlay
    overlay = Image.new('RGBA', (orig_w, orig_h), (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)

    box_count = 0
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w * h < FILTER_THRESHOLD_AREA:
            continue
        box_count += 1
        # Draw filled contour as rectangle or polygon
        polygon = [tuple(pt[0]) for pt in cnt]
        overlay_draw.polygon(polygon, fill=overlay_color)

    # Composite overlay onto original
    orig_img_rgba = orig_img.convert('RGBA')
    result_img = Image.alpha_composite(orig_img_rgba, overlay)   

    # # draw mask on the original image
    # draw = ImageDraw.Draw(orig_img)
    # for cnt in contours:
    #     x, y, w, h = cv2.boundingRect(cnt)

    #     # filter small filter
    #     if w * h < FILTER_THRESHOLD_AREA:
    #         continue
    #     draw.rectangle([x, y, x + w, y + h], outline='red', width=2)

    # save predicted visualization
    os.makedirs(os.path.dirname(predict_output_path), exist_ok=True)
    result_img.save(predict_output_path)

    print(f"Input image:       {image_path}")
    print(f"Mask saved at:     {mask_output_path}")
    print(f"Prediction saved:  {predict_output_path}")
    print(f"Detected boxes:    {len(contours)}")


if __name__ == '__main__':
    model = load_model(MODEL_PATH, device)
    test_image(model, IMAGE_PATH, mask_output_path, predict_output_path, THRESHOLD, OVERLAY_COLOR)