"""
train_ST_005.py
===============
Dedicated training script for the VTUAV train_ST_005 short-term dataset split.

Usage:
    # Full multi-stage training (default)
    python train_ST_005.py

    # Single stage
    python train_ST_005.py --stage 1

    # Resume from checkpoint
    python train_ST_005.py --resume checkpoints/ST005/vthmft_plus_ST005_stage1_best.pth

    # Debug run (fast sanity check)
    python train_ST_005.py --debug

Data layout expected:
    data/VTUAV/short-term/train/
        car_114/ rgb/ ir/ rgb.txt ir.txt
        car_115/ ...
        ...
"""

import os
import sys
import time
import argparse
import yaml
import logging
import torch
import numpy as np
from torch.utils.data import DataLoader, random_split

from datasets.vtuav import VTUAVDataset
from datasets.sampler import RGBTTrackingPairDataset
from training.trainer import MultiStageTrainer

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("train_ST_005")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ST005_DATA_ROOT = "./data/VTUAV/short-term/train"
CONFIG_PATH     = "configs/vthmft_plus.yaml"
CHECKPOINT_DIR  = "checkpoints/ST005"
LOG_DIR         = "outputs/ST005"
VAL_SPLIT_RATIO = 0.15   # 15% held out for validation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _banner(msg):
    bar = "=" * 64
    log.info(bar); log.info(f"  {msg}"); log.info(bar)

def _load_config(path):
    if os.path.exists(path):
        with open(path, "r") as f:
            cfg = yaml.safe_load(f) or {}
        log.info(f"Loaded config: {path}")
    else:
        cfg = {}
        log.warning(f"Config '{path}' not found - using defaults.")
    return cfg

def _check_dataset(root):
    if not os.path.isdir(root):
        return False
    subdirs = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    return len(subdirs) > 0

def _split_dataset(pair_ds, val_ratio, seed=42):
    total   = len(pair_ds)
    n_val   = max(1, int(total * val_ratio))
    n_train = total - n_val
    gen     = torch.Generator().manual_seed(seed)
    return random_split(pair_ds, [n_train, n_val], generator=gen)

def _make_loader(subset, batch_size, num_workers, shuffle):
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=torch.cuda.is_available(),
    )

def _log_result(stage, ep, total_ep, train_loss, val_loss, ep_time):
    vs = f"{val_loss:.4f}" if val_loss is not None else "N/A"
    log.info(
        f"Stage {stage} | Epoch {ep:3d}/{total_ep} | "
        f"Train: {train_loss:.4f} | Val: {vs} | Time: {ep_time:.1f}s"
    )

def _save_metrics(log_path, entries):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    write_hdr = not os.path.exists(log_path)
    with open(log_path, "a") as f:
        if write_hdr:
            f.write("stage\tepoch\ttrain_loss\tval_loss\tepoch_time\n")
        for e in entries:
            vl = f"{e['val_loss']:.6f}" if e.get("val_loss") is not None else "N/A"
            f.write(f"{e['stage']}\t{e['epoch']}\t{e['train_loss']:.6f}\t{vl}\t{e['epoch_time']:.2f}\n")


# ---------------------------------------------------------------------------
# Validation pass
# ---------------------------------------------------------------------------
def run_validation(trainer, val_loader):
    trainer.model.eval()
    total_loss = 0.0
    device = trainer.device
    with torch.no_grad():
        for batch in val_loader:
            x_rgb   = batch["x_rgb"].to(device)
            x_ir    = batch["x_ir"].to(device)
            gt_bbox = batch["bbox"].to(device)
            out     = trainer.model(x_rgb, x_ir)
            l_bbox  = trainer.criterion_bbox(out["pred_bbox"], gt_bbox)
            l_cls   = trainer.criterion_cls(out["r_final"], gt_bbox)
            l_div   = out.get("div_loss", torch.tensor(0.0, device=device))
            loss    = l_bbox + trainer.lambda_cls * l_cls + trainer.lambda_div * l_div
            if "pred_iou" in out and out["pred_iou"] is not None:
                loss += trainer.lambda_iou * trainer.criterion_bbox(out["pred_bbox"], gt_bbox)
            total_loss += loss.item()
    return total_loss / max(1, len(val_loader))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="VT-HMFT+ train_ST_005 Training")
    parser.add_argument("--config",  type=str, default=CONFIG_PATH)
    parser.add_argument("--model",   type=str, default="vthmft_plus",
                        choices=["hmft", "vthmft_plus"])
    parser.add_argument("--stage",   type=str, default="all",
                        choices=["1", "2", "3", "4", "all"])
    parser.add_argument("--epochs",  type=int, default=None)
    parser.add_argument("--batch",   type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--resume",  type=str, default=None)
    parser.add_argument("--data",    type=str, default=ST005_DATA_ROOT)
    parser.add_argument("--debug",   action="store_true")
    args = parser.parse_args()

    _banner("VT-HMFT+  |  train_ST_005  |  Multi-Stage Training")
    log.info(f"PyTorch  : {torch.__version__}")
    log.info(f"Device   : {'CUDA - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    log.info(f"Data root: {os.path.abspath(args.data)}")

    # -- Config ---------------------------------------------------------------
    config  = _load_config(args.config)
    train_c = config.setdefault("training", {})
    if args.epochs  is not None: train_c["epochs"]     = args.epochs
    if args.batch   is not None: train_c["batch_size"] = args.batch
    if args.workers is not None: train_c["num_workers"] = args.workers

    epochs      = train_c.get("epochs",      30)
    batch_size  = train_c.get("batch_size",   8)
    num_workers = train_c.get("num_workers",  2)
    seed        = train_c.get("seed",         42)

    if args.debug:
        log.warning("[DEBUG] Overriding: 1 epoch, batch=2, sequences capped at 4")
        epochs = 1; batch_size = 2

    torch.manual_seed(seed)
    np.random.seed(seed)

    # -- Dataset --------------------------------------------------------------
    if not _check_dataset(args.data):
        log.error(
            f"\n  Dataset NOT found at: {args.data}\n"
            "  Make sure train_ST_005.zip was extracted there.\n"
            "  Expected: {data}/car_114/rgb/, {data}/car_114/ir/, ..."
        )
        sys.exit(1)

    log.info(f"Loading VTUAVDataset from: {args.data}")
    vtuav_ds = VTUAVDataset(args.data, split="train", is_short_term=True)
    total_seqs = len(vtuav_ds)

    if total_seqs == 0:
        log.error("VTUAVDataset discovered 0 valid sequences. Check folder structure.")
        sys.exit(1)

    log.info(f"Sequences found: {total_seqs}")

    if args.debug and total_seqs > 4:
        vtuav_ds.sequences = vtuav_ds.sequences[:4]
        log.warning("[DEBUG] Capped to 4 sequences.")

    ds_cfg  = config.get("dataset", {})
    pair_ds = RGBTTrackingPairDataset(
        vtuav_ds,
        search_factor=ds_cfg.get("search_factor",   4.0),
        template_factor=ds_cfg.get("template_factor", 2.0),
        output_sz=ds_cfg.get("img_size", 288),
        is_train=True,
    )

    log.info(f"Pair dataset: {len(pair_ds)} samples  (valid seqs: {len(pair_ds.valid_seqs)})")

    if len(pair_ds) == 0:
        log.error("No valid tracking pairs. Sequences need >= 5 frames + bounding boxes.")
        sys.exit(1)

    train_sub, val_sub = _split_dataset(pair_ds, VAL_SPLIT_RATIO, seed)
    log.info(f"Train samples: {len(train_sub)}  |  Val samples: {len(val_sub)}")

    train_loader = _make_loader(train_sub, batch_size, num_workers, shuffle=True)
    val_loader   = _make_loader(val_sub, max(1, batch_size // 2), num_workers, shuffle=False)

    # -- Trainer --------------------------------------------------------------
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR,        exist_ok=True)

    trainer = MultiStageTrainer(
        model_type=args.model, config=config, checkpoint_dir=CHECKPOINT_DIR
    )
    n_params = sum(p.numel() for p in trainer.model.parameters())
    log.info(f"Model: {args.model.upper()}  |  Parameters: {n_params:,}")

    start_epoch = 0
    if args.resume:
        if os.path.exists(args.resume):
            start_epoch = trainer.load_checkpoint(args.resume)
            log.info(f"Resumed from '{args.resume}' at epoch {start_epoch}")
        else:
            log.warning(f"Checkpoint '{args.resume}' not found - starting fresh.")

    target_stages = [1, 2, 3, 4] if args.stage == "all" else [int(args.stage)]
    log.info(f"Training stages: {target_stages}  |  Epochs per stage: {epochs}")

    log_path    = os.path.join(LOG_DIR, "train_ST_005_metrics.tsv")
    log_entries = []
    best_val    = {}
    overall_t   = time.time()

    # -- Training loop --------------------------------------------------------
    for stage in target_stages:
        _banner(f"Stage {stage}  |  {args.model.upper()}")
        best_val[stage] = float("inf")
        best_ckpt = None

        for ep in range(start_epoch + 1, epochs + 1):
            train_loss, ep_time = trainer.train_epoch(train_loader, stage=stage)
            val_loss            = run_validation(trainer, val_loader)
            _log_result(stage, ep, epochs, train_loss, val_loss, ep_time)

            log_entries.append({
                "stage": stage, "epoch": ep,
                "train_loss": train_loss, "val_loss": val_loss,
                "epoch_time": ep_time,
            })

            # Best checkpoint
            if val_loss < best_val[stage]:
                best_val[stage] = val_loss
                name = f"{args.model}_ST005_stage{stage}_best.pth"
                best_ckpt = trainer.save_checkpoint(name, stage=stage, epoch=ep, val_score=val_loss)
                log.info(f"  BEST val {val_loss:.4f} -> {best_ckpt}")

            # Periodic checkpoint every 5 epochs
            if ep % 5 == 0:
                periodic = f"{args.model}_ST005_stage{stage}_ep{ep:03d}.pth"
                trainer.save_checkpoint(periodic, stage=stage, epoch=ep, val_score=val_loss)

        _save_metrics(log_path, log_entries)
        log_entries.clear()
        log.info(f"Stage {stage} done. Best val loss: {best_val[stage]:.4f}")
        if best_ckpt:
            log.info(f"Best ckpt: {best_ckpt}")

        start_epoch = 0  # reset between stages

    # -- Final model ----------------------------------------------------------
    last_stage = target_stages[-1]
    final_ckpt = trainer.save_checkpoint(
        f"{args.model}_ST005_final.pth",
        stage=last_stage, epoch=epochs,
        val_score=best_val.get(last_stage, 0.0),
    )

    total_mins = (time.time() - overall_t) / 60
    _banner("Training Complete")
    log.info(f"Total time   : {total_mins:.1f} min")
    log.info(f"Final model  : {final_ckpt}")
    log.info(f"Metrics log  : {log_path}")
    log.info(f"Checkpoints  : {CHECKPOINT_DIR}/")


if __name__ == "__main__":
    main()
