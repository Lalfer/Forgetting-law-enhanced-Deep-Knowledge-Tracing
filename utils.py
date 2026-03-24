"""
工具函数模块 - 包含评估指标、绘图等功能
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve, confusion_matrix
import json
import os
import torch

def compute_auc(predictions, labels, mask):
    """计算AUC"""
    predictions = predictions[mask > 0].numpy()
    labels = labels[mask > 0].numpy()
    
    if len(np.unique(labels)) < 2:
        return 0.5
    
    return roc_auc_score(labels, predictions)

def compute_accuracy(predictions, labels, mask, threshold=0.5):
    """计算准确率"""
    predictions = predictions[mask > 0].numpy()
    labels = labels[mask > 0].numpy()
    
    pred_labels = (predictions >= threshold).astype(int)
    return accuracy_score(labels, pred_labels)

def compute_metrics(predictions, labels, mask):
    """计算所有评估指标"""
    return {
        'auc': compute_auc(predictions, labels, mask),
        'accuracy': compute_accuracy(predictions, labels, mask)
    }

def plot_training_history(history, save_path=None):
    """绘制训练历史曲线（包含Loss、AUC、ACC）"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # 损失曲线
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # AUC曲线
    axes[1].plot(history['val_auc'], label='Val AUC', color='orange')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('AUC')
    axes[1].set_title('Validation AUC')
    axes[1].legend()
    axes[1].grid(True)
    
    # ACC曲线
    axes[2].plot(history['val_acc'], label='Val ACC', color='green')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Accuracy')
    axes[2].set_title('Validation Accuracy')
    axes[2].legend()
    axes[2].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_models_comparison(dkt_history, fdkt_history, save_path=None):
    """对比DKT和F-DKT的训练历史（包含ACC比对）"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. 训练损失对比
    axes[0, 0].plot(dkt_history['train_loss'], label='DKT', color='#3498db')
    axes[0, 0].plot(fdkt_history['train_loss'], label='F-DKT', color='#e74c3c')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training Loss Comparison')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # 2. 验证损失对比
    axes[0, 1].plot(dkt_history['val_loss'], label='DKT', color='#3498db')
    axes[0, 1].plot(fdkt_history['val_loss'], label='F-DKT', color='#e74c3c')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Validation Loss Comparison')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # 3. AUC对比
    axes[1, 0].plot(dkt_history['val_auc'], label='DKT', color='#3498db')
    axes[1, 0].plot(fdkt_history['val_auc'], label='F-DKT', color='#e74c3c')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('AUC')
    axes[1, 0].set_title('Validation AUC Comparison')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # 4. ACC对比
    axes[1, 1].plot(dkt_history['val_acc'], label='DKT', color='#3498db')
    axes[1, 1].plot(fdkt_history['val_acc'], label='F-DKT', color='#e74c3c')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].set_title('Validation ACC Comparison')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_roc_curve(predictions, labels, mask, save_path=None):
    """绘制ROC曲线"""
    predictions = predictions[mask > 0].numpy()
    labels = labels[mask > 0].numpy()
    
    fpr, tpr, _ = roc_curve(labels, predictions)
    auc = roc_auc_score(labels, predictions)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_confusion_matrix(predictions, labels, mask, save_path=None, threshold=0.5):
    """绘制混淆矩阵"""
    predictions = predictions[mask > 0].numpy()
    labels = labels[mask > 0].numpy()
    
    pred_labels = (predictions >= threshold).astype(int)
    cm = confusion_matrix(labels, pred_labels)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def save_history(history, save_path):
    """保存训练历史"""
    with open(save_path, 'w') as f:
        json.dump(history, f, indent=2)

def load_history(load_path):
    """加载训练历史"""
    with open(load_path, 'r') as f:
        return json.load(f)

def save_checkpoint(model, optimizer, epoch, history, save_path):
    """保存训练检查点"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'history': history
    }
    torch.save(checkpoint, save_path)

def load_checkpoint(model, optimizer, load_path, device=None):
    """加载训练检查点"""
    if device is None:
        device = torch.device('cpu')
    checkpoint = torch.load(load_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'], checkpoint['history']

def set_seed(seed):
    """设置随机种子"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
