import numpy as np

def compute_center_location_error(box1, box2):
    """
    Computes Center Location Error (CLE) in pixels between two [x, y, w, h] boxes.
    """
    cx1 = box1[0] + box1[2] / 2.0
    cy1 = box1[1] + box1[3] / 2.0
    cx2 = box2[0] + box2[2] / 2.0
    cy2 = box2[1] + box2[3] / 2.0

    return float(np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2))

def calculate_precision_curve(cles, max_threshold=50, num_thresholds=51):
    """
    Calculates precision plot curve over location error thresholds from 0 to 50 pixels.
    Returns (thresholds, precision_rates, precision_at_20px).
    """
    thresholds = np.linspace(0, max_threshold, num_thresholds)
    cles = np.array(cles)

    if len(cles) == 0:
        return thresholds, np.zeros_like(thresholds), 0.0

    rates = []
    for th in thresholds:
        rate = np.mean(cles <= th)
        rates.append(rate)

    rates = np.array(rates)
    prec_at_20 = float(rates[20]) if len(rates) > 20 else float(rates[-1])
    return thresholds, rates, prec_at_20
