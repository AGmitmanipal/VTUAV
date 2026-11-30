import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image

class GlobalRedetectionModule(nn.Module):
    """
    Global Re-detection Module for HMFT-LT Long-Term Tracking.
    Triggers coarse candidate grid search when local tracking confidence falls below threshold.
    Reinitializes tracker once candidate similarity score exceeds threshold.
    """
    def __init__(self, redetection_threshold=0.25, num_grid_candidates=9):
        super().__init__()
        self.redetection_threshold = redetection_threshold
        self.num_grid_candidates = num_grid_candidates

    def generate_candidate_boxes(self, img_w, img_h, target_w, target_h):
        """Generates coarse spatial grid proposals over the full frame."""
        boxes = []
        rows = cols = int(self.num_grid_candidates ** 0.5)
        step_x = (img_w - target_w) / max(1, cols - 1) if cols > 1 else 0
        step_y = (img_h - target_h) / max(1, rows - 1) if rows > 1 else 0

        for r in range(rows):
            for c in range(cols):
                gx = c * step_x
                gy = r * step_y
                boxes.append([gx, gy, target_w, target_h])

        return boxes

    def redetect(self, model, img_rgb, img_ir, target_w, target_h, template_feat=None):
        """
        Executes global re-detection across candidate regions.
        Returns (best_box, max_conf, target_found)
        """
        w_img, h_img = img_rgb.size
        candidates = self.generate_candidate_boxes(w_img, h_img, target_w, target_h)
        
        best_conf = 0.0
        best_box = candidates[0]
        
        # Evaluate candidate regions in coarse pass
        for box in candidates:
            x, y, w, h = box
            crop_rgb = img_rgb.crop((int(x), int(y), int(x + w), int(y + h))).resize((288, 288))
            crop_ir  = img_ir.crop((int(x), int(y), int(x + w), int(y + h))).resize((288, 288))

            t_rgb = TF.normalize(TF.to_tensor(crop_rgb), mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).unsqueeze(0)
            t_ir  = TF.normalize(TF.to_tensor(crop_ir), mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).unsqueeze(0)

            with torch.no_grad():
                out = model(t_rgb, t_ir)
                conf = torch.max(out['r_final']).item()

            if conf > best_conf:
                best_conf = conf
                best_box = box

        target_found = best_conf >= self.redetection_threshold
        return best_box, best_conf, target_found
