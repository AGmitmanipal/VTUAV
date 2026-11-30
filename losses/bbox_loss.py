import torch
import torch.nn as nn
import torch.nn.functional as F

def bbox_iou_ciou(pred, target):
    """
    Computes Complete IoU (CIoU) / Generalized IoU (GIoU) for [x, y, w, h] boxes.
    """
    pred_x1, pred_y1 = pred[:, 0], pred[:, 1]
    pred_x2, pred_y2 = pred[:, 0] + pred[:, 2], pred[:, 1] + pred[:, 3]

    target_x1, target_y1 = target[:, 0], target[:, 1]
    target_x2, target_y2 = target[:, 0] + target[:, 2], target[:, 1] + target[:, 3]

    inter_x1 = torch.max(pred_x1, target_x1)
    inter_y1 = torch.max(pred_y1, target_y1)
    inter_x2 = torch.min(pred_x2, target_x2)
    inter_y2 = torch.min(pred_y2, target_y2)

    inter_w = (inter_x2 - inter_x1).clamp(min=0.0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0.0)
    inter_area = inter_w * inter_h

    pred_area = (pred_x2 - pred_x1) * (pred_y2 - pred_y1)
    target_area = (target_x2 - target_x1) * (target_y2 - target_y1)
    union_area = pred_area + target_area - inter_area + 1e-7

    iou = inter_area / union_area

    # Enclosing box
    enc_x1 = torch.min(pred_x1, target_x1)
    enc_y1 = torch.min(pred_y1, target_y1)
    enc_x2 = torch.max(pred_x2, target_x2)
    enc_y2 = torch.max(pred_y2, target_y2)

    c2 = (enc_x2 - enc_x1)**2 + (enc_y2 - enc_y1)**2 + 1e-7
    rho2 = ((pred_x1 + pred_x2)/2.0 - (target_x1 + target_x2)/2.0)**2 + ((pred_y1 + pred_y2)/2.0 - (target_y1 + target_y2)/2.0)**2

    # Aspect ratio penalty v & alpha
    w1, h1 = pred[:, 2], pred[:, 3]
    w2, h2 = target[:, 2], target[:, 3]
    v = (4.0 / (torch.pi ** 2)) * torch.pow(torch.atan(w2 / (h2 + 1e-7)) - torch.atan(w1 / (h1 + 1e-7)), 2)
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + 1e-7)

    ciou = iou - (rho2 / c2 + alpha * v)
    return 1.0 - ciou.mean()

class BoundingBoxLoss(nn.Module):
    def __init__(self, loss_type="ciou"):
        super().__init__()
        self.loss_type = loss_type

    def forward(self, pred, target):
        if self.loss_type == "smooth_l1":
            return F.smooth_l1_loss(pred, target)
        else:
            return bbox_iou_ciou(pred, target)
