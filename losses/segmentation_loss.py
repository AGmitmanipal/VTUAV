import torch
import torch.nn as nn
import torch.nn.functional as F

class SegmentationLoss(nn.Module):
    """
    Combined Binary Cross-Entropy + Dice Loss for Target Mask Segmentation.
    """
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, pred_logits, target_mask):
        bce = F.binary_cross_entropy_with_logits(pred_logits, target_mask)
        
        pred_probs = torch.sigmoid(pred_logits)
        inter = (pred_probs * target_mask).sum(dim=(2, 3))
        union = pred_probs.sum(dim=(2, 3)) + target_mask.sum(dim=(2, 3)) + 1e-7
        dice = 1.0 - (2.0 * inter / union).mean()

        return self.bce_weight * bce + self.dice_weight * dice
