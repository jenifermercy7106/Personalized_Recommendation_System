"""
utils.py
--------
Small shared helper functions used across notebooks and scripts.
Keeping these in one place avoids copy-pasting the same code in every
notebook (a good practice in real-world data science projects).
"""

import os

# Project root = one level up from this file's folder structure assumption:
# app/ , data/ , models/ , notebooks/ , images/ all live next to each other.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
IMAGES_DIR = os.path.join(PROJECT_ROOT, "images")


def ensure_dirs():
    """Create the standard project folders if they don't already exist."""
    for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, IMAGES_DIR]:
        os.makedirs(d, exist_ok=True)


def savefig(fig, name):
    """Save a matplotlib figure into the images/ folder with consistent settings."""
    ensure_dirs()
    path = os.path.join(IMAGES_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved figure: {path}")
    return path
