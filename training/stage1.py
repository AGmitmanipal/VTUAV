from .trainer import MultiStageTrainer

def run_stage(stage_num, model_type='vthmft_plus', dataloader=None, config=None, epochs=5):
    trainer = MultiStageTrainer(model_type=model_type, config=config)
    print(f"=== Starting Training Stage {stage_num} ({model_type}) ===")
    
    best_loss = float('inf')
    for ep in range(epochs):
        loss, ep_time = trainer.train_epoch(dataloader, stage=stage_num)
        print(f"Stage {stage_num} | Epoch {ep+1}/{epochs} | Loss: {loss:.4f} | Time: {ep_time:.2f}s")
        if loss < best_loss:
            best_loss = loss
            trainer.save_checkpoint(f"stage{stage_num}_best.pth", stage=stage_num, epoch=ep+1, val_score=loss)
            
    trainer.save_checkpoint(f"stage{stage_num}_last.pth", stage=stage_num, epoch=epochs, val_score=loss)
    print(f"=== Stage {stage_num} Completed. Best Loss: {best_loss:.4f} ===")
    return trainer
