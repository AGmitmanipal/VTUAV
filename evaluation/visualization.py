import os
import cv2
import numpy as np

class ResultVisualizer:
    """
    Renders visual tracking outputs including RGB, Thermal, Bounding Boxes, Confidence,
    Modality Weights, and Response Maps.
    """
    def __init__(self, output_dir="outputs/visualizations"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def draw_tracking_frame(self, img_rgb, img_ir, pred_bbox, gt_bbox=None, info=None):
        """
        Draws side-by-side RGB | Thermal frame with bounding box overlays and status metrics text.
        """
        if isinstance(img_rgb, str):
            img_rgb = cv2.imread(img_rgb)
        if isinstance(img_ir, str):
            img_ir = cv2.imread(img_ir)

        h, w = img_rgb.shape[:2]
        if img_ir.shape[:2] != (h, w):
            img_ir = cv2.resize(img_ir, (w, h))

        canvas = np.hstack([img_rgb.copy(), img_ir.copy()])

        # Draw GT box (Green)
        if gt_bbox is not None:
            gx, gy, gw, gh = [int(v) for v in gt_bbox]
            cv2.rectangle(canvas, (gx, gy), (gx + gw, gy + gh), (0, 255, 0), 2)
            cv2.rectangle(canvas, (w + gx, gy), (w + gx + gw, gy + gh), (0, 255, 0), 2)

        # Draw Predicted Box (Red)
        if pred_bbox is not None:
            px, py, pw, ph = [int(v) for v in pred_bbox]
            cv2.rectangle(canvas, (px, py), (px + pw, py + ph), (0, 0, 255), 2)
            cv2.rectangle(canvas, (w + px, py), (w + px + pw, py + ph), (0, 0, 255), 2)

        # Overlay text status metrics
        if info is not None:
            conf = info.get('confidence', 0.0)
            mod_w = info.get('mod_weights', [0.5, 0.5])
            adf_w = info.get('adf_weights', [0.5, 0.5])
            
            text1 = f"Conf: {conf:.2f} | RGB W: {mod_w[0]:.2f} | Thermal W: {mod_w[1]:.2f}"
            text2 = f"ADF (E_c: {adf_w[0]:.2f}, E_d: {adf_w[1]:.2f})"
            
            cv2.putText(canvas, text1, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(canvas, text2, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return canvas

    def render_response_heatmap(self, response_map):
        """Converts 2D scalar response map to a colored jet heatmap."""
        r_min, r_max = response_map.min(), response_map.max()
        norm_r = (response_map - r_min) / (r_max - r_min + 1e-6)
        heatmap = (norm_r * 255).astype(uint8) if 'uint8' in str(norm_r.dtype) else (norm_r * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        return heatmap_colored

    def save_visualization(self, canvas, seq_name, frame_idx):
        seq_dir = os.path.join(self.output_dir, seq_name)
        os.makedirs(seq_dir, exist_ok=True)
        save_path = os.path.join(seq_dir, f"frame_{frame_idx:04d}.jpg")
        cv2.imwrite(save_path, canvas)
        return save_path
