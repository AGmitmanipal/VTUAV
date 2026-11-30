import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import TruncatedResNet50, BackboneConfig
from .cif import ComplementaryImageFusion
from .dff import DiscriminativeFeatureFusionPlus
from .small_object_fpn import SmallObjectFPN
from .adf import AdaptiveDecisionFusionPlus
from .iou_head import IoUHead
from .segmentation_head import TargetSegmentationHead
from .temporal_module import TemporalConsistencyModule

class HMFTBaseline(nn.Module):
    """
    Standard HMFT Baseline model inspired by original paper.
    - Truncated ResNet-50 backbones for RGB and Thermal
    - Complementary Image Fusion (CIF)
    - Discriminative Feature Fusion (DFF)
    - Adaptive Decision Fusion (ADF)
    - Classification & IoU prediction heads
    """
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg
        
        # Dual backbones
        rgb_config = BackboneConfig(architecture="resnet50", pretrained=True, in_channels=3)
        ir_config = BackboneConfig(architecture="resnet50", pretrained=True, in_channels=3)

        self.rgb_backbone = TruncatedResNet50(rgb_config)
        self.ir_backbone = TruncatedResNet50(ir_config)

        # Baseline CIF without cross attention
        self.cif = ComplementaryImageFusion(in_channels=1024, out_channels=256, use_cross_attention=False)
        # Baseline DFF without spatial attention
        self.dff = DiscriminativeFeatureFusionPlus(in_channels=1024, out_channels=256, use_spatial_attention=False)

        # Classifier response generators
        self.cls_c = nn.Conv2d(256, 1, kernel_size=3, padding=1)
        self.cls_d = nn.Conv2d(256, 1, kernel_size=3, padding=1)

        # Baseline ADF
        self.adf = AdaptiveDecisionFusionPlus(in_channels=1)

        # IoU Head
        self.iou_head = IoUHead(in_channels=256)

    def forward(self, x_rgb, x_ir):
        # Extract features (layer3 = C4: 1024 ch)
        feat_rgb = self.rgb_backbone(x_rgb)['layer3']
        feat_ir  = self.ir_backbone(x_ir)['layer3']

        f_comp, div_loss = self.cif(feat_rgb, feat_ir)
        f_d, mod_weights = self.dff(feat_rgb, feat_ir)

        r_c = self.cls_c(f_comp)
        r_d = self.cls_d(f_d)

        r_final, adf_weights = self.adf(r_c, r_d)
        pred_bbox, pred_iou = self.iou_head(f_d)

        return {
            'r_final': r_final,
            'r_c': r_c,
            'r_d': r_d,
            'div_loss': div_loss,
            'mod_weights': mod_weights,
            'adf_weights': adf_weights,
            'pred_bbox': pred_bbox,
            'pred_iou': pred_iou
        }


class VTHMFTPlus(nn.Module):
    """
    VT-HMFT+ Research-Grade Extension.
    - Dual Truncated ResNet-50 Backbones (C2, C3, C4, C5)
    - Complementary Image Fusion+ (CIF+) with Cross-Modal Attention and Symmetric KL divergence loss
    - Discriminative Feature Fusion+ (DFF+) with Channel & Spatial Attention & Interpretable Modality Weights
    - Small-Object FPN fusing C3, C4, C5 for high-resolution target representation
    - Adaptive Decision Fusion+ (ADF+) with Softmax normalized spatial/modality confidence attention
    - IoU Head & Bounding Box Regression
    - Optional Target Segmentation Decoder Head
    - Temporal Consistency Loss Module
    """
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or {}

        # Dual backbones
        rgb_config = BackboneConfig(architecture="resnet50", pretrained=True, in_channels=3)
        ir_config = BackboneConfig(architecture="resnet50", pretrained=True, in_channels=3)

        self.rgb_backbone = TruncatedResNet50(rgb_config)
        self.ir_backbone = TruncatedResNet50(ir_config)

        # Small Object FPN
        self.use_small_object_fpn = self.cfg.get('use_small_object_fpn', True)
        if self.use_small_object_fpn:
            self.rgb_fpn = SmallObjectFPN(in_channels_list=[512, 1024, 2048], out_channels=256)
            self.ir_fpn  = SmallObjectFPN(in_channels_list=[512, 1024, 2048], out_channels=256)
            fusion_in_channels = 256
        else:
            fusion_in_channels = 1024

        # CIF+ and DFF+
        self.cif_plus = ComplementaryImageFusion(
            in_channels=fusion_in_channels,
            out_channels=256,
            use_cross_attention=self.cfg.get('use_cross_attention', True)
        )
        self.dff_plus = DiscriminativeFeatureFusionPlus(
            in_channels=fusion_in_channels,
            out_channels=256,
            use_spatial_attention=self.cfg.get('use_spatial_attention', True)
        )

        # Classifiers
        self.cls_c = nn.Conv2d(256, 1, kernel_size=3, padding=1)
        self.cls_d = nn.Conv2d(256, 1, kernel_size=3, padding=1)

        # ADF+
        self.adf_plus = AdaptiveDecisionFusionPlus(in_channels=1)

        # IoU Head
        self.iou_head = IoUHead(in_channels=256)

        # Optional Segmentation Head
        self.use_segmentation = self.cfg.get('use_segmentation', True)
        if self.use_segmentation:
            self.seg_head = TargetSegmentationHead(in_channels=256, out_channels=1)

        # Temporal Consistency Module
        self.temporal_module = TemporalConsistencyModule()

    def forward(self, x_rgb, x_ir):
        # Backbone feature extraction
        feat_rgb_dict = self.rgb_backbone(x_rgb)
        feat_ir_dict  = self.ir_backbone(x_ir)

        if self.use_small_object_fpn:
            f_rgb = self.rgb_fpn(feat_rgb_dict['layer2'], feat_rgb_dict['layer3'], feat_rgb_dict['layer4'])
            f_ir  = self.ir_fpn(feat_ir_dict['layer2'], feat_ir_dict['layer3'], feat_ir_dict['layer4'])
        else:
            f_rgb = feat_rgb_dict['layer3']
            f_ir  = feat_ir_dict['layer3']

        # CIF+
        f_comp, div_loss = self.cif_plus(f_rgb, f_ir)

        # DFF+
        f_d, mod_weights = self.dff_plus(f_rgb, f_ir)

        # Classifier responses
        r_c = self.cls_c(f_comp)
        r_d = self.cls_d(f_d)

        # ADF+
        r_final, adf_weights = self.adf_plus(r_c, r_d)

        # IoU prediction
        pred_bbox, pred_iou = self.iou_head(f_d)

        # Segmentation mask prediction if enabled
        mask_pred = self.seg_head(f_d, target_size=x_rgb.shape[2:]) if self.use_segmentation else None

        return {
            'r_final': r_final,
            'r_c': r_c,
            'r_d': r_d,
            'div_loss': div_loss,
            'mod_weights': mod_weights,
            'adf_weights': adf_weights,
            'pred_bbox': pred_bbox,
            'pred_iou': pred_iou,
            'mask_pred': mask_pred,
            'f_comp': f_comp,
            'f_d': f_d
        }
