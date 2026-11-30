import torch
import numpy as np
from PIL import Image
from .sample_generator import SampleGenerator
from .classifier import DiMPDiscriminativeClassifier
from .online_update import OnlineFilterUpdater
from .redetection import GlobalRedetectionModule

class RGBTTracker:
    """
    Unified RGB-T Visual Tracker executing local tracking, discriminative classification,
    modality weighting, and long-term global re-detection.
    """
    def __init__(self, model, cfg=None):
        self.model = model
        self.model.eval()
        self.device = next(model.parameters()).device if len(list(model.parameters())) > 0 else torch.device('cpu')

        self.cfg = cfg or {}
        self.search_generator = SampleGenerator(search_factor=self.cfg.get('search_factor', 4.0), output_sz=288)
        self.classifier = DiMPDiscriminativeClassifier(in_channels=256)
        self.updater = OnlineFilterUpdater(
            update_interval=self.cfg.get('update_interval', 5),
            confidence_threshold=self.cfg.get('confidence_threshold', 0.45),
            learning_rate=self.cfg.get('learning_rate', 0.01)
        )
        self.redetector = GlobalRedetectionModule(
            redetection_threshold=self.cfg.get('redetection_threshold', 0.25)
        )

        self.prev_bbox = None
        self.target_lost = False
        self.frame_count = 0

    def initialize(self, img_rgb, img_ir, init_bbox):
        """Initializes target state and model filter on the first frame."""
        self.prev_bbox = [float(b) for b in init_bbox]
        self.target_lost = False
        self.frame_count = 0

        # Extract initial search region
        t_rgb, t_ir, _ = self.search_generator.crop_search_region(img_rgb, img_ir, self.prev_bbox)
        t_rgb, t_ir = t_rgb.to(self.device), t_ir.to(self.device)

        with torch.no_grad():
            out = self.model(t_rgb, t_ir)
            f_d = out['f_d']
            self.classifier.initialize_filter(f_d, self.prev_bbox)

    def track(self, img_rgb, img_ir):
        """Processes current RGB-T frame and predicts target bounding box."""
        self.frame_count += 1

        if self.target_lost and self.cfg.get('use_redetection', True):
            target_w, target_h = self.prev_bbox[2], self.prev_bbox[3]
            redet_box, redet_conf, target_found = self.redetector.redetect(
                self.model, img_rgb, img_ir, target_w, target_h
            )
            if target_found:
                self.prev_bbox = redet_box
                self.target_lost = False

        # Extract search region centered on previous target position
        t_rgb, t_ir, crop_info = self.search_generator.crop_search_region(img_rgb, img_ir, self.prev_bbox)
        t_rgb, t_ir = t_rgb.to(self.device), t_ir.to(self.device)

        with torch.no_grad():
            out = self.model(t_rgb, t_ir)

        r_final = out['r_final'] # (1, 1, H, W)
        max_val, max_idx = torch.max(r_final.view(-1), dim=0)
        confidence_score = float(max_val.item())

        # Determine target center in local crop coordinates
        h_resp, w_resp = r_final.shape[2:]
        idx_val = max_idx.item()
        r_y = (idx_val // w_resp) / float(h_resp) * 288.0
        r_x = (idx_val % w_resp) / float(w_resp) * 288.0

        # Combine with predicted box scale from IoU Head
        pred_bbox_offset = out['pred_bbox'][0].cpu().numpy()
        dx, dy, dw, dh = pred_bbox_offset

        # Local target bbox in crop space
        w_local = max(10.0, self.prev_bbox[2] / crop_info['crop_sz'] * 288.0 * (1.0 + dw))
        h_local = max(10.0, self.prev_bbox[3] / crop_info['crop_sz'] * 288.0 * (1.0 + dh))
        x_local = r_x - w_local / 2.0 + dx
        y_local = r_y - h_local / 2.0 + dy

        local_bbox = [x_local, y_local, w_local, h_local]

        # Map back to global frame space
        global_bbox = self.search_generator.map_crop_to_image(local_bbox, crop_info)

        # Update target lost state if confidence falls too low
        if confidence_score < self.cfg.get('confidence_threshold', 0.45):
            self.target_lost = True
        else:
            self.prev_bbox = global_bbox
            self.target_lost = False

        # Online model update
        if self.updater.should_update(confidence_score, self.frame_count):
            self.updater.update(self.classifier, out['f_d'], global_bbox)

        mod_w = out['mod_weights'][0].cpu().numpy() if 'mod_weights' in out and out['mod_weights'] is not None else np.array([0.5, 0.5])
        adf_w = out['adf_weights'][0].mean(dim=(1, 2)).cpu().numpy() if 'adf_weights' in out and out['adf_weights'] is not None else np.array([0.5, 0.5])

        return {
            'bbox': global_bbox,
            'confidence': confidence_score,
            'target_lost': self.target_lost,
            'r_final': r_final[0, 0].cpu().numpy(),
            'r_c': out['r_c'][0, 0].cpu().numpy() if 'r_c' in out else None,
            'r_d': out['r_d'][0, 0].cpu().numpy() if 'r_d' in out else None,
            'mod_weights': mod_w, # [w_rgb, w_ir]
            'adf_weights': adf_w, # [e_c, e_d]
            'mask_pred': out['mask_pred'][0, 0].cpu().numpy() if out.get('mask_pred') is not None else None
        }
