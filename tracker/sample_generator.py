import numpy as np
import torch
from PIL import Image
import torchvision.transforms.functional as TF

class SampleGenerator:
    """
    Helper for cropping target-centered search patches and converting coordinates back to original frame space.
    """
    def __init__(self, search_factor=4.0, output_sz=288):
        self.search_factor = search_factor
        self.output_sz = output_sz

    def crop_search_region(self, img_rgb, img_ir, prev_bbox):
        """
        img_rgb: PIL Image or numpy array
        img_ir: PIL Image or numpy array
        prev_bbox: [x, y, w, h] in original image space
        """
        if isinstance(img_rgb, np.ndarray):
            img_rgb = Image.fromarray(img_rgb)
        if isinstance(img_ir, np.ndarray):
            img_ir = Image.fromarray(img_ir)

        w_img, h_img = img_rgb.size
        x, y, w, h = prev_bbox
        cx, cy = x + w / 2.0, y + h / 2.0

        crop_sz = max(w, h) * self.search_factor
        crop_sz = max(crop_sz, 10.0)

        x1 = max(0, int(cx - crop_sz / 2.0))
        y1 = max(0, int(cy - crop_sz / 2.0))
        x2 = min(w_img, int(cx + crop_sz / 2.0))
        y2 = min(h_img, int(cy + crop_sz / 2.0))

        if x2 <= x1 or y2 <= y1:
            x1, y1, x2, y2 = 0, 0, w_img, h_img

        crop_rgb = img_rgb.crop((x1, y1, x2, y2)).resize((self.output_sz, self.output_sz))
        crop_ir  = img_ir.crop((x1, y1, x2, y2)).resize((self.output_sz, self.output_sz))

        t_rgb = TF.to_tensor(crop_rgb)
        t_ir  = TF.to_tensor(crop_ir)

        t_rgb = TF.normalize(t_rgb, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        t_ir  = TF.normalize(t_ir, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        crop_info = {
            'crop_box': [x1, y1, x2 - x1, y2 - y1],
            'orig_size': (w_img, h_img),
            'crop_sz': crop_sz
        }

        return t_rgb.unsqueeze(0), t_ir.unsqueeze(0), crop_info

    def map_crop_to_image(self, local_bbox, crop_info):
        """
        Maps predicted local crop bounding box [bx, by, bw, bh] back to original frame coordinates.
        """
        x1, y1, crop_w, crop_h = crop_info['crop_box']
        lx, ly, lw, lh = local_bbox

        scale_x = crop_w / float(self.output_sz)
        scale_y = crop_h / float(self.output_sz)

        gx = x1 + lx * scale_x
        gy = y1 + ly * scale_y
        gw = lw * scale_x
        gh = lh * scale_y

        w_img, h_img = crop_info['orig_size']
        gx = max(0.0, min(float(w_img - 1), gx))
        gy = max(0.0, min(float(h_img - 1), gy))
        gw = max(1.0, min(float(w_img - gx), gw))
        gh = max(1.0, min(float(h_img - gy), gh))

        return [gx, gy, gw, gh]
