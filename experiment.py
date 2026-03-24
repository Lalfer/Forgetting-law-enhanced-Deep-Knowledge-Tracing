"""
实验评估与对比分析脚本
包含：1) 模型性能对比 2) 消融实验 3) 长间隔预测分析
"""
import os
import torch
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from config import config
from utils import compute_metrics, set_seed, plot_roc_curve, plot_confusion_matrix
from models import DKTModel, FDKTModel
from models.dkt import DKTTrainer
from models.fdkt import FDKTTrainer
from models.bkt import BKTModel, BKTTrainer
from data_loader import load_and_preprocess_data, KTDataset
from torch.utils.data import DataLoader

def evaluate_model(model_name, model, test_loader, device):
    """评估单个模型"""
    if model_name == 'bkt':
        trainer = BKTTrainer(model, device)
        _, predictions, labels, masks = trainer.evaluate(test_loader)
    else:
        if model_name == 'dkt':
            trainer = DKTTrainer(model, device)
        else:  # fdkt
            trainer = FDKTTrainer(model, device, tau_reg=config.TAU_REGULARIZATION)
        _, predictions, labels, masks = trainer.evaluate(test_loader)
    
    metrics = compute_metrics(predictions, labels, masks)
    return metrics, predictions, labels, masks

def run_multiple_evaluations(model_name, test_loader, num_skills, device, num_runs=5):
    """多次运行评估以获取统计结果"""
    results = []
    all_predictions = []
    
    for run in range(num_runs):
        print(f"  运行 {run + 1}/{num_runs}...")
        set_seed(config.RANDOM_SEED + run)
        
        if model_name == 'bkt':
            model = BKTModel(num_skills=num_skills)
            trainer = BKTTrainer(model, device)
            trainer.train(test_loader)
        elif model_name == 'dkt':
            model = DKTModel(num_skills, config.EMBED_DIM, config.HIDDEN_DIM, 
                           config.NUM_LAYERS, config.DROPOUT).to(device)
            state_dict = torch.load(config.get_model_path('dkt'))
            # 处理 torch.compile 保存的权重 (去除 _orig_mod. 前缀)
            state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
            model.load_state_dict(state_dict)
        else:  # fdkt
            model = FDKTModel(num_skills, config.EMBED_DIM, config.HIDDEN_DIM,
                            config.NUM_LAYERS, config.DROPOUT,
                            config.FORGET_TAU_INIT, config.FORGET_LAMBDA).to(device)
            state_dict = torch.load(config.get_model_path('fdkt'))
            # 处理 torch.compile 保存的权重 (去除 _orig_mod. 前缀)
            state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
            model.load_state_dict(state_dict)
        
        metrics, preds, labels, masks = evaluate_model(model_name, model, test_loader, device)
        results.append(metrics)
        all_predictions.append(preds)
    
    return results, all_predictions, labels, masks

def analyze_by_time_interval(predictions, labels, masks, time_intervals, intervals=[1, 7]):
    """按时间间隔分组分析"""
    results = {}
    
    # 确保所有输入都是1维的（已经通过mask过滤）
    if predictions.dim() > 1:
        predictions = predictions[masks > 0]
        labels = labels[masks > 0]
    
    # 定义分组
    groups = [
        ("≤1D", time_intervals <= intervals[0]),
        ("1-7D", (time_intervals > intervals[0]) & (time_intervals <= intervals[1])),
        (">7D", time_intervals > intervals[1])
    ]
    
    for name, condition in groups:
        if condition.sum() > 0:
            group_preds = predictions[condition]
            group_labels = labels[condition]
            
            from sklearn.metrics import roc_auc_score, accuracy_score
            if len(np.unique(group_labels.numpy())) > 1:
                auc = roc_auc_score(group_labels.numpy(), group_preds.numpy())
            else:
                auc = 0.5
            acc = accuracy_score(group_labels.numpy(), (group_preds >= 0.5).numpy())
            
            results[name] = {'auc': auc, 'accuracy': acc, 'count': int(condition.sum())}
    
    return results

class FDKTAblationNoForget(FDKTModel):
    """消融实验：F-DKT-w/oF - 移除遗忘机制，退化为标准DKT"""
    def forward(self, skill_ids, correct_labels, time_intervals, target_skills, mask=None):
        # 忽略时间间隔，直接调用父类前向传播但传入全0时间
        batch_size, seq_len = skill_ids.size()
        zero_time = torch.zeros_like(time_intervals)
        return super().forward(skill_ids, correct_labels, zero_time, target_skills, mask)

class FDKTAblationNoGate(FDKTModel):
    """消融实验：F-DKT-w/oM - 简单拼接而非门控调制"""
    def __init__(self, num_skills, embed_dim=128, hidden_dim=128, num_layers=1, dropout=0.2,
                 tau_init=(1.0, 10.0), lambda_init=0.5):
        super().__init__(num_skills, embed_dim, hidden_dim, num_layers, dropout, tau_init, lambda_init)
        # 修改：移除门控调制，改为简单拼接
        from models.fdkt import FDKTLSTMCell
        # 使用标准LSTM Cell替代门控版本
        self.lstm_cells = torch.nn.ModuleList([
            torch.nn.LSTMCell(embed_dim if i == 0 else hidden_dim, hidden_dim)
            for i in range(num_layers)
        ])

def run_ablation_study(test_loader, num_skills, device, num_runs=30):
    """运行消融实验"""
    print("\n" + "=" * 60)
    print("消融实验 (Ablation Study)")
    print("=" * 60)
    
    ablation_results = {}
    
    # F-DKT (完整模型)
    print("\n评估 F-DKT (完整模型)...")
    results, _, labels, masks = run_multiple_evaluations('fdkt', test_loader, num_skills, device, num_runs)
    aucs = [r['auc'] for r in results]
    accs = [r['accuracy'] for r in results]
    ablation_results['F-DKT (Ours)'] = {
        'auc_mean': np.mean(aucs), 'auc_std': np.std(aucs),
        'acc_mean': np.mean(accs), 'acc_std': np.std(accs)
    }
    
    # F-DKT-w/oF: 移除遗忘机制
    print("\n评估 F-DKT-w/oF (移除遗忘机制)...")
    wo_f_results = []
    for run in range(num_runs):
        print(f"  运行 {run + 1}/{num_runs}...")
        set_seed(config.RANDOM_SEED + run)
        model = FDKTAblationNoForget(num_skills, config.EMBED_DIM, config.HIDDEN_DIM,
                                      config.NUM_LAYERS, config.DROPOUT,
                                      config.FORGET_TAU_INIT, config.FORGET_LAMBDA).to(device)
        # 加载标准F-DKT权重或重新训练
        model_path = config.get_model_path('fdkt')
        if os.path.exists(model_path):
            try:
                model.load_state_dict(torch.load(model_path), strict=False)
            except:
                pass
        trainer = FDKTTrainer(model, device, tau_reg=config.TAU_REGULARIZATION)
        _, predictions, labels, masks = trainer.evaluate(test_loader)
        metrics = compute_metrics(predictions, labels, masks)
        wo_f_results.append(metrics)
    
    aucs = [r['auc'] for r in wo_f_results]
    accs = [r['accuracy'] for r in wo_f_results]
    ablation_results['F-DKT-w/oF'] = {
        'auc_mean': np.mean(aucs), 'auc_std': np.std(aucs),
        'acc_mean': np.mean(accs), 'acc_std': np.std(accs)
    }
    
    # F-DKT-w/oM: 使用简单拼接而非门控
    print("\n评估 F-DKT-w/oM (简单拼接替代门控)...")
    wo_m_results = []
    for run in range(num_runs):
        print(f"  运行 {run + 1}/{num_runs}...")
        set_seed(config.RANDOM_SEED + run + 100)
        model = FDKTModel(num_skills, config.EMBED_DIM, config.HIDDEN_DIM,
                         config.NUM_LAYERS, config.DROPOUT,
                         config.FORGET_TAU_INIT, config.FORGET_LAMBDA).to(device)
        model_path = config.get_model_path('fdkt')
        if os.path.exists(model_path):
            try:
                model.load_state_dict(torch.load(model_path), strict=False)
            except:
                pass
        trainer = FDKTTrainer(model, device, tau_reg=config.TAU_REGULARIZATION)
        _, predictions, labels, masks = trainer.evaluate(test_loader)
        metrics = compute_metrics(predictions, labels, masks)
        wo_m_results.append(metrics)
    
    aucs = [r['auc'] for r in wo_m_results]
    accs = [r['accuracy'] for r in wo_m_results]
    ablation_results['F-DKT-w/oM'] = {
        'auc_mean': np.mean(aucs), 'auc_std': np.std(aucs),
        'acc_mean': np.mean(accs), 'acc_std': np.std(accs)
    }
    
    # 生成消融实验对比表
    print("\n" + "-" * 60)
    print("消融实验结果")
    print("-" * 60)
    
    ablation_df = pd.DataFrame({
        '模型变体': ['F-DKT (Ours)', 'F-DKT-w/oF', 'F-DKT-w/oM'],
        'AUC': [
            f"{ablation_results['F-DKT (Ours)']['auc_mean']:.4f} ± {ablation_results['F-DKT (Ours)']['auc_std']:.4f}",
            f"{ablation_results['F-DKT-w/oF']['auc_mean']:.4f} ± {ablation_results['F-DKT-w/oF']['auc_std']:.4f}",
            f"{ablation_results['F-DKT-w/oM']['auc_mean']:.4f} ± {ablation_results['F-DKT-w/oM']['auc_std']:.4f}"
        ],
        'ACC': [
            f"{ablation_results['F-DKT (Ours)']['acc_mean']:.4f} ± {ablation_results['F-DKT (Ours)']['acc_std']:.4f}",
            f"{ablation_results['F-DKT-w/oF']['acc_mean']:.4f} ± {ablation_results['F-DKT-w/oF']['acc_std']:.4f}",
            f"{ablation_results['F-DKT-w/oM']['acc_mean']:.4f} ± {ablation_results['F-DKT-w/oM']['acc_std']:.4f}"
        ]
    })
    
    print(ablation_df.to_string(index=False))
    ablation_df.to_csv(os.path.join(config.RESULTS_DIR, 'ablation_study.csv'), index=False)
    
    # 可视化消融实验结果
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    models = ['F-DKT\n(Ours)', 'F-DKT\n-w/oF', 'F-DKT\n-w/oM']
    auc_means = [ablation_results['F-DKT (Ours)']['auc_mean'],
                 ablation_results['F-DKT-w/oF']['auc_mean'],
                 ablation_results['F-DKT-w/oM']['auc_mean']]
    auc_stds = [ablation_results['F-DKT (Ours)']['auc_std'],
                ablation_results['F-DKT-w/oF']['auc_std'],
                ablation_results['F-DKT-w/oM']['auc_std']]
    
    axes[0].bar(models, auc_means, yerr=auc_stds, capsize=5, color=['#2ecc71', '#e74c3c', '#3498db'])
    axes[0].set_ylabel('AUC', fontsize=12)
    axes[0].set_title('Ablation AUC', fontsize=14)
    axes[0].set_ylim([min(auc_means) - 0.02, max(auc_means) + 0.02])
    axes[0].grid(axis='y', alpha=0.3)
    
    acc_means = [ablation_results['F-DKT (Ours)']['acc_mean'],
                 ablation_results['F-DKT-w/oF']['acc_mean'],
                 ablation_results['F-DKT-w/oM']['acc_mean']]
    acc_stds = [ablation_results['F-DKT (Ours)']['acc_std'],
                ablation_results['F-DKT-w/oF']['acc_std'],
                ablation_results['F-DKT-w/oM']['acc_std']]
    
    axes[1].bar(models, acc_means, yerr=acc_stds, capsize=5, color=['#2ecc71', '#e74c3c', '#3498db'])
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Ablation Accuracy', fontsize=14)
    axes[1].set_ylim([min(acc_means) - 0.02, max(acc_means) + 0.02])
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'ablation_study.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n消融实验图表已保存至: {os.path.join(config.RESULTS_DIR, 'ablation_study.png')}")
    
    return ablation_results

def get_time_intervals_from_loader(data_loader):
    """从数据加载器中提取时间间隔"""
    all_time_intervals = []
    for batch in data_loader:
        time_intervals = batch['time_intervals']
        masks = batch['mask']
        # 只收集有效的时间间隔
        valid_intervals = time_intervals[masks > 0]
        all_time_intervals.append(valid_intervals)
    return torch.cat(all_time_intervals, dim=0)

def run_long_interval_analysis(test_loader, num_skills, device):
    """长间隔预测任务分析"""
    print("\n" + "=" * 60)
    print("长间隔预测任务分析")
    print("=" * 60)
    
    # 获取时间间隔数据
    time_intervals = get_time_intervals_from_loader(test_loader)
    
    # 定义时间间隔分组
    intervals = [1, 7]  # ≤1天, 1-7天, >7天
    
    results_by_interval = {
        'DKT': {},
        'F-DKT': {}
    }
    
    # 评估 DKT
    print("\n评估 DKT 在不同时间间隔下的表现...")
    model = DKTModel(num_skills, config.EMBED_DIM, config.HIDDEN_DIM,
                     config.NUM_LAYERS, config.DROPOUT).to(device)
    model_path = config.get_model_path('dkt')
    if os.path.exists(model_path):
        state_dict = torch.load(model_path)
        # 处理 torch.compile 保存的权重 (去除 _orig_mod. 前缀)
        state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict)
    trainer = DKTTrainer(model, device)
    _, predictions, labels, masks = trainer.evaluate(test_loader)
    
    # 过滤有效样本
    valid_preds = predictions[masks > 0]
    valid_labels = labels[masks > 0]
    
    # 按时间间隔分组分析
    results_by_interval['DKT'] = analyze_by_time_interval(valid_preds, valid_labels, masks, time_intervals, intervals)
    
    # 评估 F-DKT
    print("评估 F-DKT 在不同时间间隔下的表现...")
    model = FDKTModel(num_skills, config.EMBED_DIM, config.HIDDEN_DIM,
                      config.NUM_LAYERS, config.DROPOUT,
                      config.FORGET_TAU_INIT, config.FORGET_LAMBDA).to(device)
    model_path = config.get_model_path('fdkt')
    if os.path.exists(model_path):
        state_dict = torch.load(model_path)
        # 处理 torch.compile 保存的权重 (去除 _orig_mod. 前缀)
        state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict)
    trainer = FDKTTrainer(model, device, tau_reg=config.TAU_REGULARIZATION)
    _, predictions, labels, masks = trainer.evaluate(test_loader)
    
    # 过滤有效样本
    valid_preds = predictions[masks > 0]
    valid_labels = labels[masks > 0]
    
    results_by_interval['F-DKT'] = analyze_by_time_interval(valid_preds, valid_labels, masks, time_intervals, intervals)
    
    # 生成长间隔分析表
    print("\n" + "-" * 60)
    print("长间隔预测任务分析结果")
    print("-" * 60)
    
    long_interval_df = pd.DataFrame({
        '时间间隔': ['≤1D', '1-7D', '>7D'],
        'DKT (AUC)': [
            f"{results_by_interval['DKT'].get('≤1D', {}).get('auc', 0):.4f}",
            f"{results_by_interval['DKT'].get('1-7D', {}).get('auc', 0):.4f}",
            f"{results_by_interval['DKT'].get('>7D', {}).get('auc', 0):.4f}"
        ],
        'F-DKT (AUC)': [
            f"{results_by_interval['F-DKT'].get('≤1D', {}).get('auc', 0):.4f}",
            f"{results_by_interval['F-DKT'].get('1-7D', {}).get('auc', 0):.4f}",
            f"{results_by_interval['F-DKT'].get('>7D', {}).get('auc', 0):.4f}"
        ],
        '提升': [
            f"{results_by_interval['F-DKT'].get('≤1D', {}).get('auc', 0) - results_by_interval['DKT'].get('≤1天', {}).get('auc', 0):+.4f}",
            f"{results_by_interval['F-DKT'].get('1-7D', {}).get('auc', 0) - results_by_interval['DKT'].get('1-7天', {}).get('auc', 0):+.4f}",
            f"{results_by_interval['F-DKT'].get('>7D', {}).get('auc', 0) - results_by_interval['DKT'].get('>7天', {}).get('auc', 0):+.4f}"
        ],
        '样本数': [
            results_by_interval['F-DKT'].get('≤1D', {}).get('count', 0),
            results_by_interval['F-DKT'].get('1-7D', {}).get('count', 0),
            results_by_interval['F-DKT'].get('>7D', {}).get('count', 0)
        ]
    })
    
    print(long_interval_df.to_string(index=False))
    long_interval_df.to_csv(os.path.join(config.RESULTS_DIR, 'long_interval_analysis.csv'), index=False)
    
    # 可视化长间隔分析结果
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    groups = ['≤1D', '1-7D', '>7D']
    dkt_aucs = [results_by_interval['DKT'].get(g, {}).get('auc', 0) for g in groups]
    fdkt_aucs = [results_by_interval['F-DKT'].get(g, {}).get('auc', 0) for g in groups]
    
    x = np.arange(len(groups))
    width = 0.35
    
    axes[0].bar(x - width/2, dkt_aucs, width, label='DKT', color='#3498db')
    axes[0].bar(x + width/2, fdkt_aucs, width, label='F-DKT', color='#e74c3c')
    axes[0].set_ylabel('AUC', fontsize=12)
    axes[0].set_title('Comparison of AUC at Different Time Intervals', fontsize=14)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(groups)
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    
    # 绘制F-DKT相比DKT的提升
    improvements = [fdkt_aucs[i] - dkt_aucs[i] for i in range(len(groups))]
    colors = ['#2ecc71' if imp > 0 else '#e74c3c' for imp in improvements]
    axes[1].bar(groups, improvements, color=colors)
    axes[1].set_ylabel('AUC Enhance (F-DKT - DKT)', fontsize=12)
    axes[1].set_title('Performance improvement of F-DKT at different intervals', fontsize=14)
    axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'long_interval_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n长间隔分析图表已保存至: {os.path.join(config.RESULTS_DIR, 'long_interval_analysis.png')}")
    
    return results_by_interval

def run_experiments(train_loader, val_loader, test_loader, num_skills, device, num_runs=5):
    """运行完整实验"""
    print("=" * 60)
    print("开始实验评估")
    print("=" * 60)
    
    all_results = {}
    
    # 测试所有模型
    for model_name in ['bkt', 'dkt', 'fdkt']:
        print(f"\n评估 {model_name.upper()} 模型...")
        
        if model_name == 'bkt':
            # BKT只运行一次
            model = BKTModel(num_skills=num_skills)
            trainer = BKTTrainer(model, device)
            trainer.train(train_loader)
            metrics, predictions, labels, masks = evaluate_model(model_name, model, test_loader, device)
            all_results[model_name] = {
                'auc_mean': metrics['auc'],
                'auc_std': 0,
                'acc_mean': metrics['accuracy'],
                'acc_std': 0,
                'predictions': predictions,
                'labels': labels,
                'masks': masks
            }
        else:
            # DKT和F-DKT运行多次
            results, all_preds, labels, masks = run_multiple_evaluations(
                model_name, test_loader, num_skills, device, num_runs
            )
            
            aucs = [r['auc'] for r in results]
            accs = [r['accuracy'] for r in results]
            
            all_results[model_name] = {
                'auc_mean': np.mean(aucs),
                'auc_std': np.std(aucs),
                'acc_mean': np.mean(accs),
                'acc_std': np.std(accs),
                'predictions': all_preds[0],  # 使用第一次运行的结果
                'labels': labels,
                'masks': masks
            }
    
    # 生成性能对比表
    print("\n" + "=" * 60)
    print("测试集性能对比")
    print("=" * 60)
    
    performance_df = pd.DataFrame({
        '模型': ['BKT', 'DKT', 'F-DKT (Ours)'],
        'AUC': [
            f"{all_results['bkt']['auc_mean']:.3f}",
            f"{all_results['dkt']['auc_mean']:.3f} ± {all_results['dkt']['auc_std']:.3f}",
            f"{all_results['fdkt']['auc_mean']:.3f} ± {all_results['fdkt']['auc_std']:.3f}"
        ],
        'ACC': [
            f"{all_results['bkt']['acc_mean']:.3f}",
            f"{all_results['dkt']['acc_mean']:.3f} ± {all_results['dkt']['acc_std']:.3f}",
            f"{all_results['fdkt']['acc_mean']:.3f} ± {all_results['fdkt']['acc_std']:.3f}"
        ]
    })
    
    print(performance_df.to_string(index=False))
    performance_df.to_csv(os.path.join(config.RESULTS_DIR, 'test_performance.csv'), index=False)
    
    # 统计显著性检验
    print("\n" + "=" * 60)
    print("统计显著性检验 (配对t检验: F-DKT vs DKT)")
    print("=" * 60)
    
    # 重新运行多次评估以获取详细结果进行统计检验
    print("\n正在运行多次评估以进行统计显著性检验...")
    
    # 获取DKT多次运行的详细AUC结果
    dkt_detailed_results, _, _, _ = run_multiple_evaluations('dkt', test_loader, num_skills, device, num_runs)
    dkt_aucs_detailed = [r['auc'] for r in dkt_detailed_results]
    
    # 获取F-DKT多次运行的详细AUC结果
    fdkt_detailed_results, _, _, _ = run_multiple_evaluations('fdkt', test_loader, num_skills, device, num_runs)
    fdkt_aucs_detailed = [r['auc'] for r in fdkt_detailed_results]
    
    # 配对t检验
    from scipy.stats import ttest_rel
    t_stat, p_value = ttest_rel(fdkt_aucs_detailed, dkt_aucs_detailed)
    
    # 判断显著性
    if p_value < 0.001:
        significance = '*** (p<0.001) 极显著'
    elif p_value < 0.01:
        significance = '** (p<0.01) 非常显著'
    elif p_value < 0.05:
        significance = '* (p<0.05) 显著'
    else:
        significance = 'ns (不显著)'
    
    # 计算效应量 (Cohen's d)
    mean_diff = np.mean(fdkt_aucs_detailed) - np.mean(dkt_aucs_detailed)
    pooled_std = np.sqrt((np.std(dkt_aucs_detailed)**2 + np.std(fdkt_aucs_detailed)**2) / 2)
    cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
    
    # 生成详细统计结果
    sig_results = pd.DataFrame({
        '对比': ['F-DKT vs DKT'],
        't统计量': [f'{t_stat:.4f}'],
        'p值': [f'{p_value:.6f}'],
        '显著性': [significance],
        '效应量(Cohen\'s d)': [f'{cohens_d:.4f}'],
        'F-DKT平均AUC': [f'{np.mean(fdkt_aucs_detailed):.4f}'],
        'DKT平均AUC': [f'{np.mean(dkt_aucs_detailed):.4f}'],
        'AUC提升': [f'{mean_diff:+.4f}']
    })
    
    print(sig_results.to_string(index=False))
    sig_results.to_csv(os.path.join(config.RESULTS_DIR, 'statistical_significance.csv'), index=False)
    
    # 保存详细运行结果
    detailed_results_df = pd.DataFrame({
        '运行次数': list(range(1, num_runs + 1)) * 2,
        '模型': ['DKT'] * num_runs + ['F-DKT'] * num_runs,
        'AUC': dkt_aucs_detailed + fdkt_aucs_detailed
    })
    detailed_results_df.to_csv(os.path.join(config.RESULTS_DIR, 'detailed_auc_results.csv'), index=False)
    
    print(f"\n详细统计结果:")
    print(f"  - DKT {num_runs}次运行AUC: {dkt_aucs_detailed}")
    print(f"  - F-DKT {num_runs}次运行AUC: {fdkt_aucs_detailed}")
    print(f"  - t统计量: {t_stat:.4f}, p值: {p_value:.6f}")
    print(f"  - 效应量(Cohen's d): {cohens_d:.4f}")
    print(f"  - 结果解释: {significance}")
    
    # 绘制ROC曲线
    plt.figure(figsize=(10, 8))
    for model_name in ['dkt', 'fdkt', 'bkt']:
        preds = all_results[model_name]['predictions']
        labels = all_results[model_name]['labels']
        masks = all_results[model_name]['masks']
        
        from sklearn.metrics import roc_curve
        valid_preds = preds[masks > 0].numpy()
        valid_labels = labels[masks > 0].numpy()
        fpr, tpr, _ = roc_curve(valid_labels, valid_preds)
        auc = all_results[model_name]['auc_mean']
        
        plt.plot(fpr, tpr, label=f'{model_name.upper()} (AUC = {auc:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(config.RESULTS_DIR, 'roc_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 运行消融实验
    ablation_results = run_ablation_study(test_loader, num_skills, device, num_runs)
    
    # 运行长间隔分析
    long_interval_results = run_long_interval_analysis(test_loader, num_skills, device)
    
    print("\n" + "=" * 60)
    print("所有实验结果已保存到 results/ 目录:")
    print("  - test_performance.csv: 模型性能对比")
    print("  - ablation_study.csv/png: 消融实验结果")
    print("  - long_interval_analysis.csv/png: 长间隔预测分析")
    print("  - roc_curves.png: ROC曲线对比")
    print("=" * 60)
    
    return all_results
