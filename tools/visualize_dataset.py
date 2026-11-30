import os
import sys
import cv2
import numpy as np
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datasets.vtuav import VTUAVDataset
from datasets.annotations import load_mask

def generate_dataset_analysis_visualizations(dataset_root="./data/VTUAV", output_dir="outputs/dataset_analysis"):
    os.makedirs(output_dir, exist_ok=True)
    if not os.path.exists(dataset_root):
        from tools.inspect_dataset import create_mock_vtuav_dataset
        create_mock_vtuav_dataset(dataset_root)

    dataset = VTUAVDataset(dataset_root, split='all')

    if len(dataset) == 0:
        from tools.inspect_dataset import create_mock_vtuav_dataset
        create_mock_vtuav_dataset(dataset_root)
        dataset = VTUAVDataset(dataset_root, split='all')

    print(f"Generating visual analysis samples for dataset at '{output_dir}'...")

    for i in range(min(5, len(dataset))):
        meta = dataset[i]
        seq_name = meta['name']
        
        if meta['num_frames'] == 0:
            continue

        rgb_path = meta['rgb_files'][0]
        ir_path  = meta['ir_files'][0]

        img_rgb = cv2.imread(rgb_path)
        img_ir  = cv2.imread(ir_path)

        if img_rgb is None or img_ir is None:
            continue

        h, w = img_rgb.shape[:2]
        if img_ir.shape[:2] != (h, w):
            img_ir = cv2.resize(img_ir, (w, h))

        # 1. Draw Bounding Box Sample
        canvas_bbox = np.hstack([img_rgb.copy(), img_ir.copy()])
        if meta['boxes'] is not None and len(meta['boxes']) > 0:
            x, y, bw, bh = [int(v) for v in meta['boxes'][0]]
            cv2.rectangle(canvas_bbox, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
            cv2.rectangle(canvas_bbox, (w + x, y), (w + x + bw, y + bh), (0, 255, 0), 2)
            cv2.putText(canvas_bbox, f"GT BBox: [{x},{y},{bw},{bh}]", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        bbox_out_path = os.path.join(output_dir, f"{seq_name}_bbox_sample.jpg")
        cv2.imwrite(bbox_out_path, canvas_bbox)

        # 2. Draw Mask Sample
        canvas_mask = np.hstack([img_rgb.copy(), img_ir.copy()])
        if meta['mask_files'] is not None and len(meta['mask_files']) > 0:
            mask = load_mask(meta['mask_files'][0])
            if mask is not None:
                mask_colored = np.zeros_like(img_rgb)
                mask_colored[mask > 0] = [0, 0, 255] # Red mask overlay
                
                canvas_mask_left = cv2.addWeighted(img_rgb, 0.7, mask_colored, 0.3, 0)
                canvas_mask_right = cv2.addWeighted(img_ir, 0.7, mask_colored, 0.3, 0)
                canvas_mask = np.hstack([canvas_mask_left, canvas_mask_right])
                cv2.putText(canvas_mask, "GT Mask Overlay", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        mask_out_path = os.path.join(output_dir, f"{seq_name}_mask_sample.jpg")
        cv2.imwrite(mask_out_path, canvas_mask)

    print(f"Visual analysis samples successfully saved to '{output_dir}'.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="VTUAV Dataset Visualization")
    parser.add_argument("--root", type=str, default="./data/VTUAV", help="VTUAV dataset root directory")
    parser.add_argument("--output", type=str, default="outputs/dataset_analysis", help="Output directory")
    args = parser.parse_args()

    generate_dataset_analysis_visualizations(args.root, args.output)
