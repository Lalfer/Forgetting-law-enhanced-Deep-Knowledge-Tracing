"""
训练脚本 - 支持断点续训
"""
import os
import torch
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from config import config
from utils import (
    compute_metrics, plot_training_history, save_history,
    save_checkpoint, load_checkpoint, set_seed
)
from models import DKTModel, FDKTModel
from models.dkt import DKTTrainer
from models.fdkt import FDKTTrainer
from models.bkt import BKTModel, BKTTrainer

def train_dkt(train_loader, val_loader, num_skills, device, epochs=50, patience=5, resume=False):
    """训练DKT模型"""
    print("=" * 50)
    print("训练 DKT 模型")
    print("=" * 50)
    
    model = DKTModel(
        num_skills=num_skills,
        embed_dim=config.EMBED_DIM,
        hidden_dim=config.HIDDEN_DIM,
        num_layers=config.NUM_LAYERS,
        dropout=config.DROPOUT
    ).to(device)
    
    # 启用 torch.compile 加速 (PyTorch 2.0+)
    if config.USE_COMPILE and hasattr(torch, 'compile'):
        print("启用 torch.compile 编译优化...")
        model = torch.compile(model, mode="max-autotune")
    
    trainer = DKTTrainer(model, device, lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    
    start_epoch = 0
    history = {'train_loss': [], 'val_loss': [], 'val_auc': [], 'val_acc': []}
    
    # 断点续训
    checkpoint_path = config.get_checkpoint_path('dkt')
    if resume and os.path.exists(checkpoint_path):
        print(f"从检查点恢复: {checkpoint_path}")
        start_epoch, history = load_checkpoint(model, trainer.optimizer, checkpoint_path, device)
        start_epoch += 1
    
    best_val_auc = max(history['val_auc']) if history['val_auc'] else 0
    patience_counter = 0
    
    for epoch in range(start_epoch, epochs):
        # 训练
        model.train()
        train_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            loss = trainer.train_step(batch)
            train_loss += loss
        
        avg_train_loss = train_loss / len(train_loader)
        
        # 验证
        val_loss, val_preds, val_labels, val_masks = trainer.evaluate(val_loader)
        val_metrics = compute_metrics(val_preds, val_labels, val_masks)
        
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(val_loss)
        history['val_auc'].append(val_metrics['auc'])
        history['val_acc'].append(val_metrics['accuracy'])
        
        print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, "
              f"Val Loss={val_loss:.4f}, Val AUC={val_metrics['auc']:.4f}, "
              f"Val Acc={val_metrics['accuracy']:.4f}")
        
        # 保存最佳模型
        if val_metrics['auc'] > best_val_auc:
            best_val_auc = val_metrics['auc']
            torch.save(model.state_dict(), config.get_model_path('dkt'))
            patience_counter = 0
        else:
            patience_counter += 1
        
        # 保存检查点
        if (epoch + 1) % config.SAVE_CHECKPOINT_EVERY == 0:
            save_checkpoint(model, trainer.optimizer, epoch, history, checkpoint_path)
        
        # 早停
        if patience_counter >= patience:
            print(f"早停: {patience}个epoch未改善")
            break
    
    # 保存训练历史
    save_history(history, config.get_history_path('dkt'))
    plot_training_history(history, config.get_plot_path('dkt'))
    
    return model, history

def train_fdkt(train_loader, val_loader, num_skills, device, epochs=50, patience=5, resume=False):
    """训练F-DKT模型"""
    print("=" * 50)
    print("训练 F-DKT 模型")
    print("=" * 50)

    model = FDKTModel(
        num_skills=num_skills,
        embed_dim=config.EMBED_DIM,
        hidden_dim=config.HIDDEN_DIM,
        num_layers=config.NUM_LAYERS,
        dropout=config.DROPOUT,
        tau_init=config.FORGET_TAU_INIT,
        lambda_init=config.FORGET_LAMBDA
    ).to(device)

    # 启用 torch.compile 加速 (PyTorch 2.0+)
    if config.USE_COMPILE and hasattr(torch, 'compile'):
        print("启用 torch.compile 编译优化...")
        model = torch.compile(model, mode="max-autotune")

    trainer = FDKTTrainer(
        model, device,
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
        tau_reg=config.TAU_REGULARIZATION
    )

    start_epoch = 0
    history = {'train_loss': [], 'val_loss': [], 'val_auc': [], 'val_acc': []}

    checkpoint_path = config.get_checkpoint_path('fdkt')
    if resume and os.path.exists(checkpoint_path):
        print(f"从检查点恢复: {checkpoint_path}")
        start_epoch, history = load_checkpoint(model, trainer.optimizer, checkpoint_path, device)
        start_epoch += 1
        print(f"检查点 epoch: {start_epoch-1}, 将继续从 epoch {start_epoch} 开始训练")
    
    # 检查：如果当前设置的epochs小于检查点中的start_epoch，自动延长训练轮数
    if start_epoch >= epochs:
        new_epochs = start_epoch + epochs
        print(f"警告: 检查点中已训练 {start_epoch} 轮，但配置仅设置 {epochs} 轮")
        print(f"自动调整训练轮数: {epochs} -> {new_epochs} (从检查点继续训练 {epochs} 轮)")
        epochs = new_epochs

    best_val_auc = max(history['val_auc']) if history['val_auc'] else 0
    patience_counter = 0

    for epoch in range(start_epoch, epochs):
        model.train()
        train_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            loss = trainer.train_step(batch)
            train_loss += loss

        avg_train_loss = train_loss / len(train_loader)

        val_loss, val_preds, val_labels, val_masks = trainer.evaluate(val_loader)
        val_metrics = compute_metrics(val_preds, val_labels, val_masks)

        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(val_loss)
        history['val_auc'].append(val_metrics['auc'])
        history['val_acc'].append(val_metrics['accuracy'])

        print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, "
              f"Val Loss={val_loss:.4f}, Val AUC={val_metrics['auc']:.4f}, "
              f"Val Acc={val_metrics['accuracy']:.4f}")

        if val_metrics['auc'] > best_val_auc:
            best_val_auc = val_metrics['auc']
            torch.save(model.state_dict(), config.get_model_path('fdkt'))
            patience_counter = 0
        else:
            patience_counter += 1
        
        if (epoch + 1) % config.SAVE_CHECKPOINT_EVERY == 0:
            save_checkpoint(model, trainer.optimizer, epoch, history, checkpoint_path)

        if patience_counter >= patience:
            print(f"早停: {patience}个epoch未改善")
            break

    save_history(history, config.get_history_path('fdkt'))
    plot_training_history(history, config.get_plot_path('fdkt'))

    return model, history

def train_bkt(train_loader, val_loader, num_skills, device):
    """训练BKT模型"""
    print("=" * 50)
    print("训练 BKT 模型")
    print("=" * 50)
    
    model = BKTModel(num_skills=num_skills, learning_rate=config.BKT_LEARNING_RATE)
    trainer = BKTTrainer(model, device)
    
    trainer.train(train_loader)
    
    # 保存模型参数
    import pickle
    with open(config.get_model_path('bkt').replace('.pth', '.pkl'), 'wb') as f:
        pickle.dump(model.params, f)
    
    return model, {}

def train_model(model_name, train_loader, val_loader, num_skills, device, epochs=50, patience=5, resume=False):
    """训练指定模型"""
    if model_name == 'dkt':
        return train_dkt(train_loader, val_loader, num_skills, device, epochs, patience, resume)
    elif model_name == 'fdkt':
        return train_fdkt(train_loader, val_loader, num_skills, device, epochs, patience, resume)
    elif model_name == 'bkt':
        return train_bkt(train_loader, val_loader, num_skills, device)
    else:
        raise ValueError(f"未知模型: {model_name}")
