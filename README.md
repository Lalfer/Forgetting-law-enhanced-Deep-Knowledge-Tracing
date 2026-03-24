**## 模型介绍

### 1. 深度知识追踪（DKT）

-   基于LSTM序列建模，输入为知识点ID和答题正确性，输出为下一题的正确概率预测。
-   作为本研究的主要性能基线。

### 2. 遗忘增强的深度知识追踪（F-DKT，论文核心）

-   **核心创新**：在DKT基础上引入可学习的、个性化的记忆衰减模块，并设计门控融合机制。
-   **记忆衰减模块**：基于艾宾浩斯遗忘曲线，为每个学生-知识点对维护动态记忆强度 $S_{t,k} = \exp(-\Delta t_{t,k} / \tau_{i,k})$，其中 $\tau_{i,k}$ 为可学习的个性化“记忆半衰期”参数。
-   **门控融合机制**：将计算得到的记忆强度转化为先验信号，**直接调制LSTM的遗忘门计算**，使模型在状态更新时显式考虑时间推移导致的记忆衰退。公式为：$f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f + \lambda \cdot (1 - \text{mean}(S_t)))$。

### 3. 贝叶斯知识追踪（BKT）

-   经典的概率图模型，作为传统方法的基线对比。

##目录结构

.
├── config.py              # 配置文件（超参数、路径、设备等）
├── data_loader.py         # 数据加载与预处理模块
├── train.py               # 训练脚本（支持断点续训）
├── experiment.py          # 实验评估与对比分析脚本
├── utils.py               # 评估指标、绘图等工具函数
├── run.py                 # 主入口脚本（一键运行数据预处理、训练、实验）
├── requirements.txt       # 依赖包列表
├── README.md              # 项目说明文档
├── data/                  # 数据目录
│   ├── data_clean.csv            # 清洗后的数据（预处理生成）
│   └── preprocessed_cache.pkl    # 预处理缓存文件
├── models/                # 模型定义
│   ├── __init__.py
│   ├── dkt.py            # 标准DKT模型（LSTM）
│   ├── fdkt.py           # 遗忘增强-DKT模型 (F-DKT，论文核心)
│   └── bkt.py            # 贝叶斯知识追踪模型（BKT）
└── results/              # 结果输出目录
    ├── *.pth             # 训练好的模型权重
    ├── *_checkpoint.pth  # 训练检查点（用于断点续训）
    ├── *_history.json    # 训练历史记录
    ├── *_history.png     # 训练曲线图
    ├── test_performance.csv       # 测试集性能对比
    └── statistical_significance.csv # 统计显著性检验结果

## 数据集说明

数据集经过提前清洗
数据类大致如下
 #   Column        Dtype  
---  ------        -----  
 0   user_id       int64  
 1   start_time    str    
 2   problem_type  str    
 3   correct       float64
 4   type          str    
dtypes: float64(1), int64(1), str(3)

数据预览如下

| user_id | start_time | problem_type | correct | type |
|---------|------------|--------------|---------|------|
| 0 | 61394 | 2012-09-28 15:11:27 | choose_1 | 1.0 | LinearSection |
| 1 | 61394 | 2012-10-09 11:01:52 | algebra | 1.0 | LinearSection |
| 2 | 61394 | 2013-03-07 10:53:20 | algebra | 0.0 | LinearSection |
| 3 | 61394 | 2013-08-20 19:54:56 | algebra | 1.0 | MasterySection |
| 4 | 76592 | 2012-09-10 17:20:10 | choose_1 | 1.0 | LinearSection |
| ... | ... | ... | ... | ... | ... |
| 6015315 | 227908 | 2013-08-31 00:23:38 | algebra | 0.0 | MasterySection |
| 6015316 | 227984 | 2013-08-30 10:10:55 | choose_1 | 1.0 | LinearSection |
| 6015317 | 228009 | 2013-08-31 10:23:24 | choose_1 | 0.0 | RandomChildOrderSection |
| 6015318 | 228039 | 2013-08-30 11:29:35 | algebra | 0.0 | RandomChildOrderSection |
| 6015319 | 228142 | 2013-08-30 13:41:33 | algebra | 1.0 | RandomChildOrderSection |

6015320 rows × 5 columns

### F-DKT专用配置

-   `FORGET_TAU_INIT`: 个性化遗忘参数 $\tau$ 的初始化范围。
-   `FORGET_LAMBDA`: 控制先验信号强度的可学习参数 $\lambda$ 的初始化值。
-   `TAU_REGULARIZATION`: 对 $\tau$ 参数施加的L2正则化系数，防止过拟合。

## 实验评估

### 测试集整体性能对比

-   评估指标：AUC（主要指标）、准确率（ACC）。
-   对比模型：BKT, DKT, F-DKT (Ours)。
-   使用Adam优化器，学习率设置为0.001，批大小为32。
-   采用早停策略防止过拟合，即在验证集上连续10个epoch性能不再提升时停止训练。每个模型独立运行5次，报告平均值和标准差以评估稳定性。
-   以可视化表格输出

### 消融实验 (Ablation Study)

-   **F-DKT-w/oF**: 移除遗忘机制，退化为标准DKT。
-   **F-DKT-w/oM**: 保留记忆衰减模块，但仅将记忆强度与输入简单拼接，而非使用论文提出的门控调制。
-   目的：验证记忆衰减模块和门控融合机制各自的有效性。
-   以可视化表格输出

### 长间隔预测任务分析

-   按交互间时间间隔（如 ≤1天, 1-7天, >7天）将测试样本分组。
-   目的：专门验证F-DKT模型在模拟“遗忘”效应上的优势，预期在长间隔组表现更优。
-   以可视化表格输出

### 统计显著性检验

-   使用配对t检验比较F-DKT与基线模型（DKT）性能差异的统计显著性。

## 典型实验结果（依据论文）

| 模型 | AUC | ACC | 说明 |
| :--- | :--- | :--- | :--- |
| BKT | 0.712 | 0.698 | 传统概率模型基线 |
| DKT | 0.714 | 0.712 | 深度模型基线 |
| F-DKT | 0.717 | 0.714 | 遗忘增强深度模型 |

*注：上表为论文中报告的示例数据，实际运行结果可能因随机种子、超参微调而有微小波动。*

**论文核心发现：**

1.  **性能提升**：F-DKT在AUC和ACC上均显著优于标准DKT。
2.  **消融验证**：门控融合机制（-w/oM）优于简单拼接，证明了深度融合的必要性；移除遗忘模块（-w/oF）性能下降，证明了该模块的有效性。
3.  **长间隔优势**：在>7天的长间隔预测任务中，F-DKT相比DKT的优势进一步扩大，证明其成功建模了遗忘规律。
4.  **可解释性**：模型学到的个性化参数 $\tau_{i,k}$ 能反映知识点难度和学生记忆特质，具有教育洞察价值。

## 快速开始
### 1. 一键运行完整流程（数据预处理 + 训练 + 实验）
bash

python run.py --mode all

### 2. 分步运行

仅预处理数据

bash

python run.py --mode data

仅训练模型

bash

python run.py --mode train

仅运行实验评估

bash

python run.py --mode experiment

### 3. 训练特定模型
bash

训练所有模型（默认）

python run.py --mode train --model all

训练单个模型（支持：bkt, dkt, fdkt）

python run.py --mode train --model fdkt

### 4. 调整训练超参数

bash

python run.py --mode train --epochs 50 --batch_size 64 --lr 0.001

## 输出结果

实验运行后生成：

- 📊 模型性能对比表格
- 📈 训练历史图表
- 🎯 混淆矩阵和ROC曲线
- 📋 详细评估报告
- 📁 模型权重文件

## 配置说明

可以通过以下方式配置实验：

1. 命令行参数
2. 配置文件（JSON格式）
3. 在代码中直接修改配置类

## 常见问题

### 1. 训练中断后如何恢复？

-   确保 `config.py` 中 `RESUME_FROM_CHECKPOINT = True`。
-   检查 `results/` 目录下是否存在对应的 `*_checkpoint.pth` 文件。
-   重新运行训练命令即可自动从最近一个epoch恢复。

### 2. 如何更换数据集？

-   将新的数据集（需包含 `user_id`, `skill_id(本数据集为type)`, `correct`, `timestamp` 等关键列）放置于 `data/` 目录。
-   修改 `config.py` 中的 `DATA_PATH` 指向新文件。
-   可能需要根据数据格式微调 `data_loader.py` 中的预处理逻辑。

### 3. F-DKT的“门控融合”具体代码实现在哪里？

-   在 `models/fdkt.py` 的 `FusionLayer` 或 `FKTModel` 的前向传播过程中。
-   核心是计算先验偏置 `b_t` 并将其添加到LSTM遗忘门的线性变换结果上。

## 未来改进方向（基于论文展望）

1.  **更精细的记忆模型**：探索间隔效应、学习材料难度对遗忘的影响。
2.  **多模态数据融合**：结合题目文本、学习行为日志等丰富特征。
3.  **在线学习与部署**：支持模型增量更新，并封装为可提供实时预测与学情诊断的Web服务。
4.  **可解释性工具**：开发可视化界面，展示学生个体的记忆强度变化与遗忘风险点。