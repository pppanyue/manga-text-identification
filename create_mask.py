# pip install 
from PIL import Image, ImageDraw
# pip install manga109api
import manga109api
import os


# MODIFY these directories
MANGA109_ROOT_DIR = "./Manga109_released_2023_12_07"
OUTPUT_MASK_DIR = "./masks"


def create_text_mask_from_annotation(annotation_page, save_path, image_size):
    """
    Create a binary mask from the 'text' regions by Manga109 page annotations.
    The mask will be white rectangles on black background.
    """

    width, height = image_size
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)

    for text_region in annotation_page.get("text", []):
        xmin = int(text_region["@xmin"])
        xmax = int(text_region["@xmax"])
        ymin = int(text_region["@ymin"])
        ymax = int(text_region["@ymax"])

        draw.rectangle([xmin, ymin, xmax, ymax], fill=255)

    mask.save(save_path)


def create_onomatopoeia_mask_from_annotation(annotation_page, save_path, image_size):
    """
    Create a binary mask from the 'onomatopoeia' regions by Manga109 page annotations.
    The mask will be white polygons on black background.
    """
    width, height = image_size

    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)

    for ono in annotation_page.get("onomatopoeia", []):
        polygon = []

        i = 0
        while True:
            x_key = f"@x{i}"
            y_key = f"@y{i}"
            if x_key in ono and y_key in ono:
                try:
                    x = max(0, min(width - 1, int(ono[x_key])))
                    y = max(0, min(height - 1, int(ono[y_key])))
                    polygon.append((x, y))
                    i += 1
                except ValueError:
                    print(f"skipping malformed coordinate: {ono[x_key]}, {ono[y_key]}")
                    break
            else:
                break

        if len(polygon) >= 3:
            try:
                draw.polygon(polygon, fill=255)
            except Exception as e:
                print(f"skipping invalid polygon {polygon}, {e}")

    try:
        mask.save(save_path)
    except Exception as e:
        print(f"Error saving mask to {save_path}: {e}")


if __name__ == "__main__":

    os.makedirs(OUTPUT_MASK_DIR, exist_ok=True)

    p = manga109api.Parser(root_dir = MANGA109_ROOT_DIR)
    books = p.books


    for book in books:
        print("Generating mask of book: ", book)
        annotation = p.get_annotation(book=book)

        text_dir = os.path.join(OUTPUT_MASK_DIR, "text", book)
        onomatopoeia_dir = os.path.join(OUTPUT_MASK_DIR, "onomatopoeia", book)
        os.makedirs(text_dir, exist_ok=True)
        os.makedirs(onomatopoeia_dir, exist_ok=True)

        for page in annotation["page"]:
            page_idx = int(page["@index"])
            img_path = p.img_path(book=book, index=page_idx)
            width = int(page["@width"])
            height = int(page["@height"])

            # Validate image size
            if width <= 0 or height <= 0:
                print(f"Invalid image dimensions: {width}x{height}. page:", page["@index"])
                continue

            text_mask_save_path = os.path.join(text_dir, f"{page_idx:03d}_mask.png")
            onomatopoeia_mask_save_path = os.path.join(onomatopoeia_dir, f"{page_idx:03d}_mask.png")

            create_text_mask_from_annotation(page, text_mask_save_path, (width, height))
            # !!!!
            # Before run this function, change the folder name: annotations_COO -> annotation, to use the manga109api
            # create_onomatopoeia_mask_from_annotation(page, onomatopoeia_mask_save_path, (width, height))
