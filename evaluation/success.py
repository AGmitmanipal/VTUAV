import numpy as np

def compute_iou(box1, box2):
    """
    Computes Intersection over Union (IoU) between two [x, y, w, h] boxes.
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    inter_x1 = max(x1, x2)
    inter_y1 = max(y1, y2)
    inter_x2 = min(x1 + w1, x2 + w2)
    inter_y2 = min(y1 + h1, y2 + h2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area1 = w1 * h1
    area2 = w2 * h2
    union_area = area1 + area2 - inter_area

    if union_area <= 0:
        return 0.0
    return float(inter_area / union_area)

def calculate_success_curve(ious, num_thresholds=100):
    """
    Calculates success rate plot curve over IoU thresholds from 0.0 to 1.0.
    Returns (thresholds, success_rates, auc_score).
    """
    thresholds = np.linspace(0.0, 1.0, num_thresholds)
    ious = np.array(ious)
    
    if len(ious) == 0:
        return thresholds, np.zeros_like(thresholds), 0.0

    rates = []
    for th in thresholds:
        rate = np.mean(ious >= th)
        rates.append(rate)

    rates = np.array(rates)
    auc_score = float(np.trapz(rates, thresholds))
    return thresholds, rates, auc_score
