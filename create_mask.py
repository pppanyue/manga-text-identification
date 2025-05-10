# pip install 
from PIL import Image, ImageDraw
# pip install manga109api
import manga109api
import os


# MODIFY these directories
MANGA109_ROOT_DIR = "./Manga109_released_2023_12_07"
OUTPUT_MASK_DIR = "./masks"


def create_mask_from_annotation(annotation_page, save_path, image_size):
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


if __name__ == "__main__":

    os.makedirs(OUTPUT_MASK_DIR, exist_ok=True)

    p = manga109api.Parser(root_dir = MANGA109_ROOT_DIR)
    books = p.books

    for book in books:
        print("Generating mask of book: ", book)
        annotation = p.get_annotation(book = book)

        output_mask_dir = OUTPUT_MASK_DIR + "/" + book
        os.makedirs(output_mask_dir, exist_ok=True)

        for page in annotation["page"]:
            page_idx = int(page["@index"])
            img_path = p.img_path(book=book, index=page_idx)
            width = int(page["@width"])
            height = int(page["@height"])

            mask_save_path = os.path.join(output_mask_dir, f"{page_idx:03d}_mask.png")
            create_mask_from_annotation(page, mask_save_path, (width, height))

