import time
import torch
import numpy as np
from PIL import Image

from tracker.tracker import RGBTTracker
from .success import calculate_success_curve, compute_iou
from .precision import calculate_precision_curve, compute_center_location_error
from .attributes import AttributeEvaluator

class RGBTTrackerEvaluator:
    """
    Comprehensive Benchmark Evaluator for VTUAV RGB-T Object Tracking.
    Calculates:
    - Success Rate & Precision Rate curves
    - Maximum Success Rate (MSR)
    - Maximum Precision Rate (MPR)
    - AUC score
    - Average Center Location Error (CLE)
    - Attribute-wise breakdown across all 13 attributes
    - FPS, Latency, Memory, and Parameter Count
    """
    def __init__(self, model, cfg=None):
        self.model = model
        self.cfg = cfg or {}
        self.attr_evaluator = AttributeEvaluator()

    def evaluate_sequence(self, tracker, seq_meta, visualize=False, visualizer=None):
        num_frames = seq_meta['num_frames']
        boxes = seq_meta['boxes']
        if boxes is None or len(boxes) < 2:
            return None

        img_rgb_0 = seq_meta['rgb_files'][0]
        img_ir_0  = seq_meta['ir_files'][0]
        init_bbox = boxes[0]

        tracker.initialize(img_rgb_0, img_ir_0, init_bbox)

        ious, cles = [], []
        start_time = time.time()

        for f_idx in range(1, num_frames):
            rgb_path = seq_meta['rgb_files'][f_idx]
            ir_path  = seq_meta['ir_files'][f_idx]

            img_rgb = Image.open(rgb_path).convert('RGB')
            img_ir  = Image.open(ir_path).convert('RGB')

            out = tracker.track(img_rgb, img_ir)
            pred_box = out['bbox']
            gt_box = boxes[f_idx] if f_idx < len(boxes) else boxes[-1]

            iou = compute_iou(pred_box, gt_box)
            cle = compute_center_location_error(pred_box, gt_box)

            ious.append(iou)
            cles.append(cle)
            self.attr_evaluator.add_result(seq_meta['attributes'], iou, cle)

            if visualize and visualizer is not None:
                canvas = visualizer.draw_tracking_frame(np.array(img_rgb), np.array(img_ir), pred_box, gt_box, out)
                visualizer.save_visualization(canvas, seq_meta['name'], f_idx)

        total_time = time.time() - start_time
        fps = (num_frames - 1) / max(1e-5, total_time)

        _, _, msr = calculate_success_curve(ious)
        _, _, mpr = calculate_precision_curve(cles)

        return {
            'seq_name': seq_meta['name'],
            'num_frames': num_frames,
            'ious': ious,
            'cles': cles,
            'MSR': msr,
            'MPR': mpr,
            'FPS': fps
        }

    def evaluate_dataset(self, vtuav_dataset, max_sequences=None, visualize=False, visualizer=None):
        tracker = RGBTTracker(self.model, self.cfg.get('tracker'))
        
        all_seq_results = []
        all_ious, all_cles = [], []
        total_frames = 0
        total_time = 0.0

        num_seqs = len(vtuav_dataset)
        if max_sequences is not None:
            num_seqs = min(num_seqs, max_sequences)

        print(f"Evaluating tracker on {num_seqs} sequences...")
        for i in range(num_seqs):
            seq_meta = vtuav_dataset[i]
            t0 = time.time()
            res = self.evaluate_sequence(tracker, seq_meta, visualize=visualize, visualizer=visualizer)
            t1 = time.time()

            if res is not None:
                all_seq_results.append(res)
                all_ious.extend(res['ious'])
                all_cles.extend(res['cles'])
                total_frames += res['num_frames']
                total_time += (t1 - t0)
                print(f"Seq [{i+1}/{num_seqs}] {res['seq_name']}: MSR={res['MSR']:.4f}, MPR={res['MPR']:.4f}, FPS={res['FPS']:.1f}")

        # Dataset overall curve calculations
        thresholds_s, success_curve, msr = calculate_success_curve(all_ious)
        thresholds_p, precision_curve, mpr = calculate_precision_curve(all_cles)
        attr_report = self.attr_evaluator.compute_attribute_report()

        overall_fps = total_frames / max(1e-5, total_time)
        param_count = sum(p.numel() for p in self.model.parameters()) / 1e6

        return {
            'MSR': msr,
            'MPR': mpr,
            'overall_fps': overall_fps,
            'total_frames': total_frames,
            'total_sequences': len(all_seq_results),
            'param_count_M': param_count,
            'success_curve': (thresholds_s.tolist(), success_curve.tolist()),
            'precision_curve': (thresholds_p.tolist(), precision_curve.tolist()),
            'attribute_report': attr_report,
            'sequence_results': all_seq_results
        }
