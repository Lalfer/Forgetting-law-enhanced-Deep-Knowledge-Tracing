"""
配置文件 - 包含超参数、路径、设备等配置
"""
import os
import torch

class Config:
    """项目配置类"""
    
    # 设备配置
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 数据路径
    DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    DATA_PATH = os.path.join(DATA_DIR, 'data_clean.csv')
    PREPROCESSED_CACHE = os.path.join(DATA_DIR, 'preprocessed_cache.pkl')
    
    # 结果输出路径
    RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
    
    # 数据预处理参数
    MAX_SEQ_LEN = 200  # 最大序列长度
    MIN_SEQ_LEN = 5    # 最小序列长度
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    
    # 模型通用参数
    EMBED_DIM = 128    # 嵌入维度
    HIDDEN_DIM = 128   # LSTM隐藏层维度
    NUM_LAYERS = 1     # LSTM层数
    DROPOUT = 0.2      # Dropout比率
    
    # F-DKT专用配置
    FORGET_TAU_INIT = (0.5, 30.0)  # 扩大tau范围：支持0.5天到30天的记忆半衰期
    FORGET_LAMBDA = 1.0            # 增强先验信号强度（从0.5提升到1.0）
    TAU_REGULARIZATION = 0.001     # 降低正则化：让tau更自由学习（从0.01降到0.001）
    
    # BKT参数
    BKT_LEARNING_RATE = 0.01  # BKT学习率
    
    # 训练参数
    EPOCHS = 80
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-5
    PATIENCE = 10       # 早停耐心值
    
    # 优化配置（通用）
    USE_BF16 = False        # 默认关闭混合精度
    USE_COMPILE = True     # 默认关闭 torch.compile
    NUM_WORKERS = 8         # 默认单进程数据加载
    PIN_MEMORY = False      # 默认关闭 pin_memory
    
    # 断点续训
    RESUME_FROM_CHECKPOINT = True
    SAVE_CHECKPOINT_EVERY = 5  # 每5个epoch保存检查点
    
    # 随机种子
    RANDOM_SEED = 42
    
    # 实验运行次数
    NUM_RUNS = 30
    
    @classmethod
    def ensure_dirs(cls):
        """确保所有必要的目录存在"""
        os.makedirs(cls.DATA_DIR, exist_ok=True)
        os.makedirs(cls.RESULTS_DIR, exist_ok=True)
    
    @classmethod
    def get_model_path(cls, model_name):
        """获取模型保存路径"""
        return os.path.join(cls.RESULTS_DIR, f'{model_name}.pth')
    
    @classmethod
    def get_checkpoint_path(cls, model_name):
        """获取检查点路径"""
        return os.path.join(cls.RESULTS_DIR, f'{model_name}_checkpoint.pth')
    
    @classmethod
    def get_history_path(cls, model_name):
        """获取训练历史路径"""
        return os.path.join(cls.RESULTS_DIR, f'{model_name}_history.json')
    
    @classmethod
    def get_plot_path(cls, model_name):
        """获取训练曲线图路径"""
        return os.path.join(cls.RESULTS_DIR, f'{model_name}_history.png')

# 全局配置实例
config = Config()
