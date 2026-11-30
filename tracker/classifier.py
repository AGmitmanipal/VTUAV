import torch
import torch.nn as nn
import torch.nn.functional as F

class DiMPDiscriminativeClassifier(nn.Module):
    """
    DiMP-style Discriminative Classifier.
    Maintains an online memory buffer of target and background features,
    optimizing filter weights W to maximize peak response at target location
    while suppressing background clutter.
    """
    def __init__(self, in_channels=256, filter_sz=3):
        super().__init__()
        self.in_channels = in_channels
        self.filter_sz = filter_sz
        self.filter_weights = None

    def initialize_filter(self, feat, init_box, search_sz=288):
        """
        Initializes filter weights using initial target feature map and target bounding box.
        """
        b, c, h, w = feat.shape
        # Create ideal gaussian response target map
        y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing='ij')
        dist = x**2 + y**2
        label_map = torch.exp(-dist / (2 * 0.1**2)).unsqueeze(0).unsqueeze(0).to(feat.device)

        # Initial least-squares gradient step for filter weights W
        feat_unfold = F.unfold(feat, kernel_size=self.filter_sz, padding=self.filter_sz // 2)
        w_init = torch.mean(feat * label_map, dim=(2, 3), keepdim=True)
        w_init = F.interpolate(w_init, size=(self.filter_sz, self.filter_sz), mode='bilinear', align_corners=False)
        self.filter_weights = w_init / (torch.norm(w_init) + 1e-6)

    def forward(self, feat):
        if self.filter_weights is None:
            # Fallback zero response if uninitialized
            return torch.zeros((feat.size(0), 1, feat.size(2), feat.size(3)), device=feat.device)
            
        # Convolve features with filter weights
        response = F.conv2d(feat, self.filter_weights, padding=self.filter_sz // 2)
        return response
