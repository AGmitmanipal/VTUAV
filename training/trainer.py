import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.vthmft_plus import VTHMFTPlus, HMFTBaseline
from losses.bbox_loss import BoundingBoxLoss
from losses.classification_loss import ClassificationLoss
from losses.divergence_loss import RepresentationDivergenceLoss
from losses.temporal_loss import TemporalLoss
from losses.segmentation_loss import SegmentationLoss

class MultiStageTrainer:
    """
    Multi-Stage Pipeline Trainer for HMFT and VT-HMFT+.
    Follows paper multi-stage training philosophy:
    - Stage 1: Train RGB & Thermal backbones + CIF+ (L_bbox + L_cls + L_div)
    - Stage 2: Freeze backbones, train DFF+ & classification heads
    - Stage 3: Freeze backbones, train ADF+ & IoU prediction head
    - Stage 4: Fine-tune classifiers, ADF+, and IoU head
    - Stage 5 / "all": End-to-end fine-tuning with low learning rate
    """
    def __init__(self, model_type='vthmft_plus', config=None, checkpoint_dir='checkpoints'):
        self.model_type = model_type
        self.config = config or {}
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Build model
        if model_type == 'vthmft_plus':
            self.model = VTHMFTPlus(self.config.get('model')).to(self.device)
        else:
            self.model = HMFTBaseline(self.config.get('model')).to(self.device)

        # Loss functions
        self.criterion_bbox = BoundingBoxLoss(loss_type=self.config.get('loss', {}).get('bbox_loss_type', 'ciou'))
        self.criterion_cls = ClassificationLoss(use_mse=True)
        self.criterion_div = RepresentationDivergenceLoss()
        self.criterion_temp = TemporalLoss()
        self.criterion_seg = SegmentationLoss()

        # Loss weights
        self.lambda_cls = self.config.get('loss', {}).get('lambda_cls', 100.0)
        self.lambda_div = self.config.get('loss', {}).get('lambda_div', 100.0)
        self.lambda_iou = self.config.get('loss', {}).get('lambda_iou', 2.0)
        self.lambda_temp = self.config.get('loss', {}).get('lambda_temp', 10.0)
        self.lambda_mask = self.config.get('loss', {}).get('lambda_mask', 1.0)

        # Optimizer & Scaler
        lr = self.config.get('training', {}).get('lr', 0.0001)
        wd = self.config.get('training', {}).get('weight_decay', 0.0001)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.config.get('training', {}).get('epochs', 20))
        
        use_amp = self.config.get('training', {}).get('mixed_precision', True) and torch.cuda.is_available()
        self.scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    def freeze_modules_for_stage(self, stage):
        """Configures parameter freeze states according to target training stage."""
        if stage == 1:
            # Stage 1: Backbones & CIF active
            for param in self.model.parameters():
                param.requires_grad = True
        elif stage == 2:
            # Stage 2: Freeze backbones
            for name, param in self.model.named_parameters():
                if 'backbone' in name:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
        elif stage == 3:
            # Stage 3: Freeze backbones, train ADF & IoU head
            for name, param in self.model.named_parameters():
                if 'backbone' in name or 'cif' in name or 'dff' in name:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
        elif stage == 4:
            # Stage 4: Fine-tune heads
            for name, param in self.model.named_parameters():
                if 'backbone' in name:
                    param.requires_grad = False
                else:
                    param.requires_grad = True

    def train_epoch(self, dataloader, stage=1):
        self.model.train()
        self.freeze_modules_for_stage(stage)
        
        total_loss = 0.0
        start_time = time.time()
        
        for batch_idx, batch in enumerate(dataloader):
            x_rgb = batch['x_rgb'].to(self.device)
            x_ir  = batch['x_ir'].to(self.device)
            gt_bbox = batch['bbox'].to(self.device)

            self.optimizer.zero_grad()
            
            with torch.amp.autocast('cuda', enabled=self.scaler.is_enabled()):
                out = self.model(x_rgb, x_ir)

                l_bbox = self.criterion_bbox(out['pred_bbox'], gt_bbox)
                l_cls  = self.criterion_cls(out['r_final'], gt_bbox)
                l_div  = out.get('div_loss', torch.tensor(0.0, device=self.device))

                loss = l_bbox + self.lambda_cls * l_cls + self.lambda_div * l_div
                
                if 'pred_iou' in out and out['pred_iou'] is not None:
                    l_iou = self.criterion_bbox(out['pred_bbox'], gt_bbox)
                    loss += self.lambda_iou * l_iou

                if out.get('mask_pred') is not None and 'mask' in batch:
                    mask_gt = batch['mask'].to(self.device)
                    l_seg = self.criterion_seg(out['mask_pred'], mask_gt)
                    loss += self.lambda_mask * l_seg

            if self.scaler.is_enabled():
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item()

        self.scheduler.step()
        epoch_time = time.time() - start_time
        avg_loss = total_loss / max(1, len(dataloader))
        return avg_loss, epoch_time

    def save_checkpoint(self, filename, stage=1, epoch=0, val_score=0.0):
        filepath = os.path.join(self.checkpoint_dir, filename)
        torch.save({
            'stage': stage,
            'epoch': epoch,
            'model_type': self.model_type,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_score': val_score
        }, filepath)
        return filepath

    def load_checkpoint(self, filepath):
        if not os.path.exists(filepath):
            return 0
        ckpt = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        if 'optimizer_state_dict' in ckpt:
            self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if 'scheduler_state_dict' in ckpt:
            self.scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        return ckpt.get('epoch', 0)
