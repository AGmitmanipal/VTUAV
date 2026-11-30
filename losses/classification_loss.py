import torch
import torch.nn as nn
import torch.nn.functional as F

class ClassificationLoss(nn.Module):
    """
    DiMP Target Classification Loss.
    Measures Mean Squared Error or Binary Cross Entropy between predicted response maps
    and soft Gaussian target labels centered at true target location.
    """
    def __init__(self, use_mse=True):
        super().__init__()
        self.use_mse = use_mse

    def generate_gaussian_label(self, shape, bbox):
        """Generates soft 2D Gaussian response map centered on target bbox."""
        b, _, h, w = shape
        labels = []
        for i in range(b):
            x, y, bw, bh = bbox[i]
            cx_norm = (x + bw / 2.0) / 288.0 * 2.0 - 1.0
            cy_norm = (y + bh / 2.0) / 288.0 * 2.0 - 1.0

            grid_y, grid_x = torch.meshgrid(
                torch.linspace(-1, 1, h, device=bbox.device),
                torch.linspace(-1, 1, w, device=bbox.device),
                indexing='ij'
            )
            dist = (grid_x - cx_norm)**2 + (grid_y - cy_norm)**2
            sigma = 0.15
            label = torch.exp(-dist / (2 * sigma**2))
            labels.append(label.unsqueeze(0))

        return torch.stack(labels, dim=0)

    def forward(self, r_pred, bbox):
        target_map = self.generate_gaussian_label(r_pred.shape, bbox)
        if self.use_mse:
            return F.mse_loss(r_pred, target_map)
        else:
            return F.binary_cross_entropy_with_logits(r_pred, target_map)
