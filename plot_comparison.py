"""
重新生成DKT和F-DKT的对比图表，包含ACC比对
"""
import os
from utils import load_history, plot_training_history, plot_models_comparison
from config import config

def main():
    # 加载历史记录
    dkt_history_path = os.path.join(config.RESULTS_DIR, 'dkt_history.json')
    fdkt_history_path = os.path.join(config.RESULTS_DIR, 'fdkt_history.json')
    
    print("加载训练历史...")
    dkt_history = load_history(dkt_history_path)
    fdkt_history = load_history(fdkt_history_path)
    
    # 重新生成单个模型的训练历史图（包含ACC）
    print("重新生成DKT训练历史图...")
    plot_training_history(
        dkt_history, 
        save_path=os.path.join(config.RESULTS_DIR, 'dkt_history.png')
    )
    
    print("重新生成F-DKT训练历史图...")
    plot_training_history(
        fdkt_history, 
        save_path=os.path.join(config.RESULTS_DIR, 'fdkt_history.png')
    )
    
    # 生成DKT vs F-DKT对比图
    print("生成DKT vs F-DKT对比图...")
    plot_models_comparison(
        dkt_history, 
        fdkt_history,
        save_path=os.path.join(config.RESULTS_DIR, 'models_comparison.png')
    )
    
    # 打印最终指标对比
    print("\n" + "=" * 50)
    print("最终验证指标对比")
    print("=" * 50)
    print(f"{'指标':<15} {'DKT':<15} {'F-DKT':<15} {'提升':<15}")
    print("-" * 50)
    
    dkt_final_auc = dkt_history['val_auc'][-1]
    fdkt_final_auc = fdkt_history['val_auc'][-1]
    auc_improve = fdkt_final_auc - dkt_final_auc
    
    dkt_final_acc = dkt_history['val_acc'][-1]
    fdkt_final_acc = fdkt_history['val_acc'][-1]
    acc_improve = fdkt_final_acc - dkt_final_acc
    
    dkt_final_loss = dkt_history['val_loss'][-1]
    fdkt_final_loss = fdkt_history['val_loss'][-1]
    loss_improve = dkt_final_loss - fdkt_final_loss
    
    print(f"{'Val AUC':<15} {dkt_final_auc:<15.4f} {fdkt_final_auc:<15.4f} {auc_improve:+.4f}")
    print(f"{'Val ACC':<15} {dkt_final_acc:<15.4f} {fdkt_final_acc:<15.4f} {acc_improve:+.4f}")
    print(f"{'Val Loss':<15} {dkt_final_loss:<15.4f} {fdkt_final_loss:<15.4f} {loss_improve:+.4f}")
    print("=" * 50)
    
    print(f"\n图表已保存到:")
    print(f"  - {os.path.join(config.RESULTS_DIR, 'dkt_history.png')}")
    print(f"  - {os.path.join(config.RESULTS_DIR, 'fdkt_history.png')}")
    print(f"  - {os.path.join(config.RESULTS_DIR, 'models_comparison.png')}")

if __name__ == '__main__':
    main()
