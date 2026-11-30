import torch
import torch.nn as nn
import torchvision.models as models

class BackboneConfig:
    """Modular Configuration for Tracking Backbone."""
    def __init__(self, architecture="resnet50", pretrained=True, trainable_layers=["layer2", "layer3", "layer4"], output_layers=["layer2", "layer3", "layer4"], in_channels=3):
        self.architecture = architecture
        self.pretrained = pretrained
        self.trainable_layers = trainable_layers
        self.output_layers = output_layers
        self.in_channels = in_channels

class TruncatedResNet50(nn.Module):
    """
    Truncated ResNet-50 Backbone for tracking.
    Extracts intermediate stage spatial feature maps:
    - C2 (layer1): 256 channels
    - C3 (layer2): 512 channels
    - C4 (layer3): 1024 channels
    - C5 (layer4): 2048 channels
    """
    def __init__(self, config=None):
        super().__init__()
        self.config = config or BackboneConfig()
        
        # Load torchvision resnet50
        if self.config.pretrained:
            weights = models.ResNet50_Weights.DEFAULT
            resnet = models.resnet50(weights=weights)
        else:
            resnet = models.resnet50(weights=None)

        # Handle Option B (1-channel input) if specified
        if self.config.in_channels != 3:
            old_conv = resnet.conv1
            self.conv1 = nn.Conv2d(self.config.in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                if self.config.in_channels == 1:
                    self.conv1.weight.copy_(old_conv.weight.sum(dim=1, keepdim=True))
        else:
            self.conv1 = resnet.conv1

        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        self.layer1 = resnet.layer1  # C2
        self.layer2 = resnet.layer2  # C3
        self.layer3 = resnet.layer3  # C4
        self.layer4 = resnet.layer4  # C5

        self.feature_channels = {
            'layer1': 256,
            'layer2': 512,
            'layer3': 1024,
            'layer4': 2048
        }

        # Freeze unselected layers
        for name, param in self.named_parameters():
            layer_matched = any(layer in name for layer in self.config.trainable_layers)
            if not layer_matched:
                param.requires_grad = False

    def forward(self, x):
        """Returns dictionary of stage feature maps."""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        c2 = self.layer1(x)   # stride 4
        c3 = self.layer2(c2)  # stride 8
        c4 = self.layer3(c3)  # stride 16
        c5 = self.layer4(c4)  # stride 32

        features = {
            'layer1': c2,
            'layer2': c3,
            'layer3': c4,
            'layer4': c5
        }

        return {k: features[k] for k in self.config.output_layers if k in features}
