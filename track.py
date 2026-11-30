import os
import sys
import argparse
import torch
import numpy as np

from datasets.vtuav import VTUAVDataset
from models.vthmft_plus import VTHMFTPlus
from tracker.tracker import RGBTTracker
from evaluation.visualization import ResultVisualizer
from tools.inspect_dataset import create_mock_vtuav_dataset

def main():
    parser = argparse.ArgumentParser(description="Single Sequence Visual Tracker Demo")
    parser.add_argument("--sequence", type=str, default=None, help="Name of sequence to track")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint")
    parser.add_argument("--visualize", action="store_true", default=True, help="Save visualization frames")
    parser.add_argument("--root", type=str, default="./data/VTUAV", help="Dataset root directory")
    args = parser.parse_args()

    dataset_root = args.root
    if not os.path.exists(dataset_root):
        create_mock_vtuav_dataset(dataset_root)

    dataset = VTUAVDataset(dataset_root, split='all')
    if len(dataset) == 0:
        create_mock_vtuav_dataset(dataset_root)
        dataset = VTUAVDataset(dataset_root, split='all')

    target_seq = args.sequence
    meta = None
    for i in range(len(dataset)):
        m = dataset[i]
        if target_seq is None or m['name'] == target_seq:
            meta = m
            break

    if meta is None:
        print(f"Sequence '{target_seq}' not found. Defaulting to first sequence: {dataset[0]['name']}")
        meta = dataset[0]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = {'use_cif': True, 'use_dff': True, 'use_adf': True, 'use_cross_attention': True, 'use_spatial_attention': True}
    model = VTHMFTPlus(cfg).to(device)

    if args.checkpoint and os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])

    tracker = RGBTTracker(model)
    visualizer = ResultVisualizer(output_dir="outputs/visualizations")

    num_frames = meta['num_frames']
    boxes = meta['boxes']

    img_rgb_0 = meta['rgb_files'][0]
    img_ir_0  = meta['ir_files'][0]
    init_bbox = boxes[0] if boxes is not None else [100, 100, 40, 50]

    print(f"Tracking sequence: '{meta['name']}' ({num_frames} frames)...")
    tracker.initialize(img_rgb_0, img_ir_0, init_bbox)

    for f_idx in range(1, num_frames):
        rgb_path = meta['rgb_files'][f_idx]
        ir_path  = meta['ir_files'][f_idx]
        
        from PIL import Image
        img_rgb = Image.open(rgb_path).convert('RGB')
        img_ir  = Image.open(ir_path).convert('RGB')

        out = tracker.track(img_rgb, img_ir)
        pred_box = out['bbox']
        gt_box = boxes[f_idx] if boxes is not None and f_idx < len(boxes) else None

        if args.visualize:
            canvas = visualizer.draw_tracking_frame(np.array(img_rgb), np.array(img_ir), pred_box, gt_box, out)
            visualizer.save_visualization(canvas, meta['name'], f_idx)

    print(f"Tracking completed! Visualizations saved under 'outputs/visualizations/{meta['name']}/'")

if __name__ == "__main__":
    main()
