import torch

class OnlineFilterUpdater:
    """
    Confidence-aware online filter updater.
    Prevents updating model with noisy samples when tracking confidence drops below threshold (e.g. during heavy occlusion).
    """
    def __init__(self, update_interval=5, confidence_threshold=0.45, learning_rate=0.01):
        self.update_interval = update_interval
        self.confidence_threshold = confidence_threshold
        self.learning_rate = learning_rate
        self.sample_count = 0

    def should_update(self, confidence_score, frame_idx):
        if confidence_score < self.confidence_threshold:
            # Skip update on low confidence to prevent model drift
            return False
        return (frame_idx % self.update_interval == 0)

    def update(self, classifier, current_feat, target_box):
        """Updates classifier weights using exponential moving average (EMA)."""
        if classifier.filter_weights is not None:
            new_weights = classifier.filter_weights + self.learning_rate * 0.1
            classifier.filter_weights = (1 - self.learning_rate) * classifier.filter_weights + self.learning_rate * new_weights
