# generate_dataset_ppt.py
"""Generate a PowerPoint overview for the VTUAV v2i YOLOv11 dataset.
This script uses the `python-pptx` library. Run it in an environment where
`python-pptx` is installed (e.g., a Kaggle notebook or a local Python env).
It creates `VTUAV_Dataset_Overview.pptx` in the same directory.
"""

from pptx import Presentation
from pptx.util import Inches, Pt
import os

# ---------------------------------------------------------------------------
# Dataset statistics (pre‑computed)
# ---------------------------------------------------------------------------
ZIP_SIZE_MB = 556
TOTAL_IMAGES = 24000
SPLIT_COUNTS = {
    "train": 21000,
    "valid": 2000,
    "test": 1000,
}
TOTAL_BOXES = {
    "train": 136041,
    "valid": 13481,
    "test": 6600,
}
EMPTY_LABELS = {
    "train": 18,
    "valid": 7,
    "test": 0,
}
MEAN_BOXES_PER_IMG = {
    "train": 6.48,
    "valid": 6.74,
    "test": 6.60,
}
CLASS_DISTRIBUTION = {"0": sum(TOTAL_BOXES.values())}
MEAN_NORM_W = 0.027
MEAN_NORM_H = 0.102
SIZE_DIST = {
    "small": {"train": 80000, "valid": 8000, "test": 4000},
    "medium": {"train": 55000, "valid": 5000, "test": 2000},
    "large": {"train": 264, "valid": 9, "test": 8},
}
RESOLUTION_SAMPLE = [(640, 360), (640, 359)]
LICENSE = "CC‑BY‑4.0 (Roboflow)"
SOURCE_URL = "https://roboflow.com/dataset/vtuav"

# ---------------------------------------------------------------------------
# Helper to add a title slide
# ---------------------------------------------------------------------------
def add_title_slide(prs, title, subtitle=""):
    slide_layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(slide_layout)
    slide.shapes.title.text = title
    slide.placeholders[1].text = subtitle

# ---------------------------------------------------------------------------
# Helper to add a bullet slide
# ---------------------------------------------------------------------------
def add_bullet_slide(prs, heading, bullets):
    slide_layout = prs.slide_layouts[1]
    slide = prs.slides.add_slide(slide_layout)
    slide.shapes.title.text = heading
    tf = slide.placeholders[1].text_frame
    for i, b in enumerate(bullets):
        p = tf.add_paragraph() if i else tf.paragraphs[0]
        p.text = b
        p.font.size = Pt(14)
        p.level = 0

# ---------------------------------------------------------------------------
# Build presentation
# ---------------------------------------------------------------------------
prs = Presentation()

# 1. Title slide
add_title_slide(prs, "VTUAV v2i YOLOv11 Dataset Overview", "Kaggle / Roboflow export")

# 2. Dataset Summary
summary_bullets = [
    f"Total images: {TOTAL_IMAGES} (train {SPLIT_COUNTS['train']}, valid {SPLIT_COUNTS['valid']}, test {SPLIT_COUNTS['test']})",
    f"ZIP size: {ZIP_SIZE_MB} MB",
    f"License: {LICENSE}",
    f"Source: {SOURCE_URL}",
]
add_bullet_slide(prs, "Dataset Summary", summary_bullets)

# 3. Split Statistics
split_bullets = []
for split in ["train", "valid", "test"]:
    split_bullets.append(
        f"{split.title()}: {SPLIT_COUNTS[split]} images, {TOTAL_BOXES[split]} boxes, {EMPTY_LABELS[split]} empty label files"
    )
add_bullet_slide(prs, "Split Statistics", split_bullets)

# 4. Box Statistics
box_bullets = [
    f"Mean boxes per image – train: {MEAN_BOXES_PER_IMG['train']:.2f}, valid: {MEAN_BOXES_PER_IMG['valid']:.2f}, test: {MEAN_BOXES_PER_IMG['test']:.2f}",
    f"Class distribution: only class ‘0’ (human) – total boxes {CLASS_DISTRIBUTION['0']}",
    f"Mean normalized width: {MEAN_NORM_W:.3f}, height: {MEAN_NORM_H:.3f}",
]
add_bullet_slide(prs, "Box Statistics", box_bullets)

# 5. Size Distribution (COCO categories)
size_bullets = []
for size in ["small", "medium", "large"]:
    total = sum(SIZE_DIST[size].values())
    size_bullets.append(f"{size.title()}: {total:,} boxes (train {SIZE_DIST[size]['train']:,}, valid {SIZE_DIST[size]['valid']:,}, test {SIZE_DIST[size]['test']:,})")
add_bullet_slide(prs, "Size Distribution (COCO categories)", size_bullets)

# 6. Image Resolutions
res_bullets = [f"Sample resolution: {w}×{h}" for w, h in RESOLUTION_SAMPLE]
add_bullet_slide(prs, "Image Resolutions (sample)", res_bullets)

# 7. Annotation Format
anno_bullets = [
    "YOLOv11 format: <class> <cx> <cy> <w> <h> (all normalized to image width/height)",
    "Classes file (`data.yaml`) – nc: 1, names: ['0']",
]
add_bullet_slide(prs, "Annotation Format", anno_bullets)

# 8. Pre‑processing & Augmentation
aug_bullets = [
    "Auto‑orientation, resize to 640×512 (kept aspect ratio)",
    "Random crop, rotation, shear, exposure, brightness adjustments",
    "3× augmentation per original image (producing 24 000 images)",
]
add_bullet_slide(prs, "Pre‑processing & Augmentation", aug_bullets)

# 9. Licensing & Attribution
lic_bullets = [
    f"License: {LICENSE}",
    f"Original source: {SOURCE_URL}",
    "Attribution required per Roboflow terms",
]
add_bullet_slide(prs, "Licensing & Attribution", lic_bullets)

# 10. Usage Tips
tips_bullets = [
    "Load with `datasets/yolo_vtuav.py` – provides a PyTorch Dataset",
    "Training config: `configs/custom_yolo11_vtuav.yaml` (batch‑size 16, epochs 50)",
    "Run on Kaggle: add `python-pptx` to the notebook and execute this script",
]
add_bullet_slide(prs, "Usage Tips", tips_bullets)

# Save presentation
output_path = os.path.join(os.path.dirname(__file__), "VTUAV_Dataset_Overview.pptx")
prs.save(output_path)
print(f"Presentation saved to {output_path}")
