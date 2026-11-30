import numpy as np
from datasets.annotations import VTUAV_ATTRIBUTES
from .success import calculate_success_curve
from .precision import calculate_precision_curve

class AttributeEvaluator:
    """
    Evaluates tracking performance across all 13 VTUAV attributes independently.
    Generates attribute-specific Success Rate, Precision, MSR, MPR, and frame counts.
    """
    def __init__(self):
        self.attr_data = {attr: {'ious': [], 'cles': [], 'num_frames': 0} for attr in VTUAV_ATTRIBUTES}

    def add_result(self, attributes_dict, iou, cle):
        for attr, is_present in attributes_dict.items():
            if is_present and attr in self.attr_data:
                self.attr_data[attr]['ious'].append(iou)
                self.attr_data[attr]['cles'].append(cle)
                self.attr_data[attr]['num_frames'] += 1

    def compute_attribute_report(self):
        report = {}
        for attr in VTUAV_ATTRIBUTES:
            ious = self.attr_data[attr]['ious']
            cles = self.attr_data[attr]['cles']
            n_frames = self.attr_data[attr]['num_frames']

            if n_frames > 0:
                _, _, msr = calculate_success_curve(ious)
                _, _, mpr = calculate_precision_curve(cles)
                avg_iou = float(np.mean(ious))
                fail_rate = float(np.mean(np.array(ious) < 0.2))
            else:
                msr, mpr, avg_iou, fail_rate = 0.0, 0.0, 0.0, 0.0

            report[attr] = {
                'MSR': msr,
                'MPR': mpr,
                'num_frames': n_frames,
                'avg_iou': avg_iou,
                'failure_rate': fail_rate
            }
        return report
