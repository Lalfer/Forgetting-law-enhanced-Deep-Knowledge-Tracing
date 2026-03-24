"""
主入口脚本 - 一键运行数据预处理、训练、实验
"""
import argparse
import os
import sys
import torch
# 启用 TF32 加速 (Ampere GPU 如 RTX 3090/4090/5090)
torch.set_float32_matmul_precision('high')

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config
from utils import set_seed
from data_loader import load_and_preprocess_data
from train import train_model
from experiment import run_experiments

def main():
    parser = argparse.ArgumentParser(description='知识追踪模型训练与评估')
    parser.add_argument('--mode', type=str, default='all',
                       choices=['all', 'data', 'train', 'experiment'],
                       help='运行模式: all-完整流程, data-仅预处理, train-仅训练, experiment-仅实验')
    parser.add_argument('--model', type=str, default='all',
                       choices=['all', 'dkt', 'fdkt', 'bkt'],
                       help='要训练的模型')
    parser.add_argument('--epochs', type=int, default=50,
                       help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='批次大小')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='学习率')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    parser.add_argument('--no_resume', action='store_true',
                       help='不恢复训练，从头开始')
    
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 确保目录存在
    config.ensure_dirs()
    
    # 更新配置
    config.EPOCHS = args.epochs
    config.BATCH_SIZE = args.batch_size
    config.LEARNING_RATE = args.lr
    config.RANDOM_SEED = args.seed
    
    print("=" * 60)
    print("知识追踪模型 - 成绩预测系统")
    print("=" * 60)
    print(f"设备: {config.DEVICE}")
    print(f"随机种子: {args.seed}")
    print(f"批次大小: {args.batch_size}")
    print(f"学习率: {args.lr}")
    print(f"训练轮数: {args.epochs}")
    print("=" * 60)
    
    train_loader, val_loader, test_loader = None, None, None
    num_skills = 0
    
    # 数据预处理
    if args.mode in ['all', 'data']:
        print("\n>>> 步骤 1: 数据预处理")
        if not os.path.exists(config.DATA_PATH):
            print(f"错误: 数据文件不存在: {config.DATA_PATH}")
            print("请确保数据文件存在，或修改config.py中的DATA_PATH")
            return
        
        train_loader, val_loader, test_loader, num_skills = load_and_preprocess_data(config)
        print(f"知识点数量: {num_skills}")
        print(f"训练样本: {len(train_loader.dataset)}")
        print(f"验证样本: {len(val_loader.dataset)}")
        print(f"测试样本: {len(test_loader.dataset)}")
    
    # 加载数据（如果跳过了预处理）
    if args.mode in ['all', 'train', 'experiment'] and train_loader is None:
        if not os.path.exists(config.PREPROCESSED_CACHE):
            print("错误: 未找到预处理缓存，请先运行数据预处理")
            return
        print("\n加载预处理数据...")
        train_loader, val_loader, test_loader, num_skills = load_and_preprocess_data(config)
        print(f"知识点数量: {num_skills}")
    
    # 模型训练
    if args.mode in ['all', 'train']:
        print("\n>>> 步骤 2: 模型训练")
        models_to_train = ['dkt', 'fdkt', 'bkt'] if args.model == 'all' else [args.model]
        
        for model_name in models_to_train:
            try:
                train_model(
                    model_name, 
                    train_loader, 
                    val_loader, 
                    num_skills, 
                    config.DEVICE,
                    epochs=args.epochs,
                    patience=config.PATIENCE,
                    resume=not args.no_resume
                )
            except Exception as e:
                print(f"训练 {model_name} 时出错: {e}")
                import traceback
                traceback.print_exc()
    
    # 实验评估
    if args.mode in ['all', 'experiment']:
        print("\n>>> 步骤 3: 实验评估")
        try:
            run_experiments(
                train_loader,
                val_loader,
                test_loader,
                num_skills,
                config.DEVICE,
                num_runs=config.NUM_RUNS
            )
        except Exception as e:
            print(f"实验评估时出错: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("所有任务完成!")
    print("=" * 60)

if __name__ == '__main__':
    main()
