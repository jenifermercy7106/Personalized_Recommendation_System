"""
generate_product_images.py
---------------------------
Generates a small synthetic image dataset representing product categories
(since PS-027's raw data is tabular and no real product photos exist).
Each category gets a distinct color palette + shape motif so a CNN can
learn a genuinely separable visual pattern (not pure noise) — this keeps
the Day 3 deliverable honest: it's a synthetic stand-in, not real product
photography, but the classification task is real and learnable.

Run: python src/generate_product_images.py
"""
import os
import random
from PIL import Image, ImageDraw

CATEGORIES = {
    "Electronics": ((30, 30, 120), "rect"),
    "Home": ((120, 80, 30), "circle"),
    "Fashion": ((150, 30, 90), "triangle"),
    "Beauty": ((200, 100, 150), "circle"),
    "Sports": ((30, 120, 40), "rect"),
    "Grocery": ((200, 160, 30), "triangle"),
}

IMG_SIZE = 64


def draw_shape(draw, shape, base_color, jitter=30):
    color = tuple(max(0, min(255, c + random.randint(-jitter, jitter))) for c in base_color)
    x0, y0 = random.randint(5, 15), random.randint(5, 15)
    x1, y1 = IMG_SIZE - random.randint(5, 15), IMG_SIZE - random.randint(5, 15)
    if shape == "rect":
        draw.rectangle([x0, y0, x1, y1], fill=color)
    elif shape == "circle":
        draw.ellipse([x0, y0, x1, y1], fill=color)
    elif shape == "triangle":
        draw.polygon([(IMG_SIZE // 2, y0), (x0, y1), (x1, y1)], fill=color)


def generate_dataset(out_dir, n_per_class=120):
    for category, (color, shape) in CATEGORIES.items():
        cat_dir = os.path.join(out_dir, category)
        os.makedirs(cat_dir, exist_ok=True)
        for i in range(n_per_class):
            bg = tuple(random.randint(230, 255) for _ in range(3))
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), bg)
            draw = ImageDraw.Draw(img)
            draw_shape(draw, shape, color)
            # add small noise dots for texture
            for _ in range(15):
                px, py = random.randint(0, IMG_SIZE - 1), random.randint(0, IMG_SIZE - 1)
                draw.point((px, py), fill=tuple(random.randint(0, 255) for _ in range(3)))
            img.save(os.path.join(cat_dir, f"{category}_{i}.png"))
    print(f"Generated synthetic product images under {out_dir}")


if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(base, "data", "product_images")
    generate_dataset(out_dir)
