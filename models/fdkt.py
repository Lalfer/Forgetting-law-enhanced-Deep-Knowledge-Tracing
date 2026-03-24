"""
遗忘增强的深度知识追踪模型 (F-DKT)
论文核心创新：引入个性化记忆衰减模块和门控融合机制
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MemoryDecayModule(nn.Module):
    """
    记忆衰减模块
    
    基于艾宾浩斯遗忘曲线，为每个学生-知识点对维护动态记忆强度:
    S_{t,k} = exp(-Δt_{t,k} / τ_{i,k})
    
    其中 τ_{i,k} 是可学习的个性化"记忆半衰期"参数
    """
    
    def __init__(self, num_skills, tau_init=(1.0, 10.0)):
        super(MemoryDecayModule, self).__init__()
        
        self.num_skills = num_skills
        
        # 可学习的个性化记忆半衰期参数 τ
        # 每个学生-知识点对都有一个独立的τ值
        self.tau = nn.Parameter(
            torch.empty(1, num_skills).uniform_(*tau_init)
        )
        
        # 确保τ为正数
        self.tau_activation = nn.Softplus()
    
    def forward(self, time_intervals):
        """
        计算记忆强度
        
        参数:
            time_intervals: 时间间隔 [batch_size, seq_len]
                           表示当前时刻与上次学习该知识点的时间差(天)
        
        返回:
            memory_strength: 记忆强度 S_{t,k} [batch_size, seq_len, num_skills]
        """
        batch_size, seq_len = time_intervals.size()
        
        # 获取有效的τ值 (确保为正)
        tau_positive = self.tau_activation(self.tau) + 1e-6  # [1, num_skills]
        
        # 扩展时间间隔以匹配所有知识点
        time_expanded = time_intervals.unsqueeze(-1)  # [batch_size, seq_len, 1]
        
        # 计算记忆强度: S = exp(-Δt / τ)
        # 对于每个知识点，使用对应的τ值
        memory_strength = torch.exp(
            -time_expanded / tau_positive.unsqueeze(0)
        )  # [batch_size, seq_len, num_skills]
        
        return memory_strength, tau_positive


class ForgetGateFusion(nn.Module):
    """
    门控融合机制
    
    将记忆强度转化为先验信号，直接调制LSTM的遗忘门计算:
    f_t = σ(W_f · [h_{t-1}, x_t] + b_f + λ · (1 - mean(S_t)))
    
    其中 λ 是控制先验信号强度的可学习参数
    """
    
    def __init__(self, hidden_dim, num_skills, lambda_init=0.5):
        super(ForgetGateFusion, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_skills = num_skills
        
        # 可学习的lambda参数，控制先验信号强度
        self.lambda_param = nn.Parameter(torch.tensor(lambda_init))
        
        # 遗忘门的线性变换 (标准LSTM组件)
        self.forget_gate_linear = nn.Linear(hidden_dim * 2, hidden_dim)
        
    def forward(self, concat_input, memory_strength, target_skills):
        """
        计算调制后的遗忘门
        
        参数:
            concat_input: 拼接的输入 [h_{t-1}, x_t] [batch_size, seq_len, hidden_dim*2]
            memory_strength: 记忆强度 [batch_size, seq_len, num_skills]
            target_skills: 目标知识点ID [batch_size, seq_len]
        
        返回:
            forget_gate: 调制后的遗忘门 [batch_size, seq_len, hidden_dim]
        """
        batch_size, seq_len = target_skills.size()
        
        # 标准遗忘门计算
        forget_linear = self.forget_gate_linear(concat_input)  # [batch_size, seq_len, hidden_dim]
        
        # 获取目标知识点的记忆强度
        target_memory = torch.gather(
            memory_strength,
            2,
            target_skills.unsqueeze(-1)
        ).squeeze(-1)  # [batch_size, seq_len]
        
        # 计算遗忘先验: (1 - S_t)
        forget_prior = 1.0 - target_memory  # [batch_size, seq_len]
        
        # 扩展维度以匹配隐藏层维度
        forget_prior_expanded = forget_prior.unsqueeze(-1)  # [batch_size, seq_len, 1]
        
        # 应用lambda参数并调制遗忘门
        # 记忆强度越低(遗忘越多)，遗忘门越开放(允许更多信息通过)
        lambda_positive = F.softplus(self.lambda_param) + 0.5  # 确保最小调制强度
        modulation = lambda_positive * forget_prior_expanded  # [batch_size, seq_len, 1]
        
        # 调制遗忘门：使用乘法调制替代加法，增强信号强度
        forget_gate = torch.sigmoid(forget_linear * (1.0 + modulation))
        
        return forget_gate, forget_prior


class FDKTLSTMCell(nn.Module):
    """
    定制化的LSTM Cell，集成遗忘门调制
    """
    
    def __init__(self, input_size, hidden_size, num_skills, lambda_init=0.5):
        super(FDKTLSTMCell, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # 输入门
        self.input_gate = nn.Linear(input_size + hidden_size, hidden_size)
        
        # 遗忘门 (将被调制)
        self.forget_gate_fusion = ForgetGateFusion(hidden_size, num_skills, lambda_init)
        
        # 输出门
        self.output_gate = nn.Linear(input_size + hidden_size, hidden_size)
        
        # 候选记忆细胞
        self.candidate_cell = nn.Linear(input_size + hidden_size, hidden_size)
        
    def forward(self, x, hidden, cell, memory_strength, target_skills):
        """
        单步前向传播
        
        参数:
            x: 输入 [batch_size, input_size]
            hidden: 上一时刻隐藏状态 [batch_size, hidden_size]
            cell: 上一时刻细胞状态 [batch_size, hidden_size]
            memory_strength: 记忆强度 [batch_size, num_skills]
            target_skills: 目标知识点 [batch_size]
        """
        batch_size = x.size(0)
        
        # 拼接输入和隐藏状态
        combined = torch.cat([x, hidden], dim=1)  # [batch_size, input_size + hidden_size]
        
        # 扩展维度以匹配门控机制
        combined_expanded = combined.unsqueeze(1)  # [batch_size, 1, input_size + hidden_size]
        target_skills_expanded = target_skills.unsqueeze(1)  # [batch_size, 1]
        memory_strength_expanded = memory_strength.unsqueeze(1)  # [batch_size, 1, num_skills]
        
        # 计算调制后的遗忘门
        forget_gate, _ = self.forget_gate_fusion(
            combined_expanded, 
            memory_strength_expanded, 
            target_skills_expanded
        )
        forget_gate = forget_gate.squeeze(1)  # [batch_size, hidden_size]
        
        # 输入门
        input_gate = torch.sigmoid(self.input_gate(combined))
        
        # 候选细胞状态
        candidate = torch.tanh(self.candidate_cell(combined))
        
        # 更新细胞状态
        cell_state = forget_gate * cell + input_gate * candidate
        
        # 输出门
        output_gate = torch.sigmoid(self.output_gate(combined))
        
        # 隐藏状态
        hidden_state = output_gate * torch.tanh(cell_state)
        
        return hidden_state, cell_state


class FDKTModel(nn.Module):
    """
    遗忘增强的深度知识追踪模型 (F-DKT)
    
    核心创新:
    1. 记忆衰减模块: 基于艾宾浩斯遗忘曲线计算动态记忆强度
    2. 门控融合机制: 将记忆强度转化为先验信号调制LSTM遗忘门
    """
    
    def __init__(self, num_skills, embed_dim=128, hidden_dim=128,
                 num_layers=1, dropout=0.2, 
                 tau_init=(1.0, 10.0), lambda_init=0.5):
        """
        参数:
            num_skills: 知识点数量
            embed_dim: 嵌入维度
            hidden_dim: LSTM隐藏层维度
            num_layers: LSTM层数
            dropout: Dropout比率
            tau_init: 个性化遗忘参数tau的初始化范围
            lambda_init: 控制先验信号强度的lambda初始化值
        """
        super(FDKTModel, self).__init__()
        
        self.num_skills = num_skills
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # 输入嵌入
        self.embedding = nn.Embedding(num_skills * 2, embed_dim)
        
        # 时间间隔嵌入 (用于编码时间信息)
        self.time_embedding = nn.Linear(1, embed_dim)
        
        # 记忆衰减模块
        self.memory_decay = MemoryDecayModule(num_skills, tau_init)
        
        # 使用自定义LSTM层
        self.lstm_cells = nn.ModuleList([
            FDKTLSTMCell(embed_dim if i == 0 else hidden_dim, 
                        hidden_dim, num_skills, lambda_init)
            for i in range(num_layers)
        ])
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # 输出层
        self.output_layer = nn.Linear(hidden_dim, num_skills)
        
    def forward(self, skill_ids, correct_labels, time_intervals, target_skills, mask=None):
        """
        前向传播
        
        参数:
            skill_ids: 知识点ID序列 [batch_size, seq_len]
            correct_labels: 答题正确性序列 [batch_size, seq_len]
            time_intervals: 时间间隔(天) [batch_size, seq_len]
            target_skills: 目标知识点ID [batch_size, seq_len]
            mask: 掩码 [batch_size, seq_len]
        
        返回:
            predictions: 预测概率 [batch_size, seq_len, num_skills]
            memory_strength: 记忆强度 [batch_size, seq_len, num_skills]
        """
        batch_size, seq_len = skill_ids.size()
        
        # 输入嵌入
        input_indices = skill_ids * 2 + correct_labels.long()
        embedded = self.embedding(input_indices)  # [batch_size, seq_len, embed_dim]
        embedded = self.dropout(embedded)
        
        # 计算记忆强度 (使用目标知识点的时间间隔)
        memory_strength, tau_values = self.memory_decay(time_intervals)
        
        # 将时间间隔信息融入输入：时间嵌入与知识点嵌入拼接
        time_feat = time_intervals.unsqueeze(-1)  # [batch_size, seq_len, 1]
        time_embedded = self.time_embedding(time_feat)  # [batch_size, seq_len, embed_dim]
        combined_input = embedded + 0.5 * time_embedded  # 残差式融合时间信息
        combined_input = self.dropout(combined_input)
        
        # 初始化LSTM状态
        hidden_states = [
            torch.zeros(batch_size, self.hidden_dim).to(skill_ids.device)
            for _ in range(self.num_layers)
        ]
        cell_states = [
            torch.zeros(batch_size, self.hidden_dim).to(skill_ids.device)
            for _ in range(self.num_layers)
        ]
        
        # 存储输出
        outputs = []
        
        # 序列前向传播
        for t in range(seq_len):
            x = combined_input[:, t, :]  # [batch_size, embed_dim]
            
            # 获取当前时刻的记忆强度和目标知识点
            current_memory = memory_strength[:, t, :]  # [batch_size, num_skills]
            current_target = target_skills[:, t]  # [batch_size]
            
            # 多层LSTM
            for layer_idx, lstm_cell in enumerate(self.lstm_cells):
                if layer_idx == 0:
                    layer_input = x
                else:
                    layer_input = hidden_states[layer_idx - 1]
                
                hidden_states[layer_idx], cell_states[layer_idx] = lstm_cell(
                    layer_input,
                    hidden_states[layer_idx],
                    cell_states[layer_idx],
                    current_memory,
                    current_target
                )
            
            # 收集最后一层的输出
            outputs.append(hidden_states[-1])
        
        # 堆叠输出
        lstm_output = torch.stack(outputs, dim=1)  # [batch_size, seq_len, hidden_dim]
        lstm_output = self.dropout(lstm_output)
        
        # 输出层
        predictions = torch.sigmoid(self.output_layer(lstm_output))
        
        return predictions, memory_strength, tau_values
    
    def predict_next(self, skill_ids, correct_labels, time_intervals, target_skills, mask=None):
        """
        预测下一题的正确概率
        
        参数:
            skill_ids: 知识点ID序列 [batch_size, seq_len]
            correct_labels: 答题正确性序列 [batch_size, seq_len]
            time_intervals: 时间间隔(天) [batch_size, seq_len]
            target_skills: 目标知识点ID [batch_size, seq_len]
            mask: 掩码 [batch_size, seq_len]
        
        返回:
            target_predictions: 目标知识点的预测概率 [batch_size, seq_len]
        """
        predictions, _, _ = self.forward(
            skill_ids, correct_labels, time_intervals, target_skills, mask
        )
        
        # 获取目标知识点的预测概率
        batch_size, seq_len = target_skills.size()
        target_predictions = torch.gather(
            predictions,
            2,
            target_skills.unsqueeze(-1)
        ).squeeze(-1)
        
        return target_predictions


class FDKTTrainer:
    """F-DKT模型训练器"""

    def __init__(self, model, device, lr=0.001, weight_decay=1e-5, tau_reg=0.01):
        self.model = model
        self.device = device
        self.criterion = nn.BCELoss(reduction='none')
        self.tau_reg = tau_reg

        # 优化器 - 对tau参数使用较小的学习率
        base_params = []
        tau_params = []

        for name, param in model.named_parameters():
            if 'tau' in name:
                tau_params.append(param)
            else:
                base_params.append(param)

        self.optimizer = torch.optim.Adam([
            {'params': base_params, 'lr': lr, 'weight_decay': weight_decay},
            {'params': tau_params, 'lr': lr * 0.1, 'weight_decay': weight_decay}
        ])

    def compute_loss(self, predictions, labels, mask, tau_values=None):
        """计算带掩码的损失，包含tau正则化"""
        # 基础BCE损失
        loss = self.criterion(predictions, labels.float())
        masked_loss = (loss * mask).sum() / (mask.sum() + 1e-8)

        # tau参数的L2正则化
        if tau_values is not None and self.tau_reg > 0:
            tau_reg_loss = self.tau_reg * torch.mean(tau_values ** 2)
            masked_loss = masked_loss + tau_reg_loss

        return masked_loss

    def train_step(self, batch):
        """单步训练"""
        self.model.train()
        self.optimizer.zero_grad()

        skill_ids = batch['skill_ids'].to(self.device)
        correct_labels = batch['correct_labels'].to(self.device)
        time_intervals = batch['time_intervals'].to(self.device)
        target_skills = batch['target_skills'].to(self.device)
        target_labels = batch['target_labels'].to(self.device)
        mask = batch['mask'].to(self.device)

        # 前向传播
        predictions, _, tau_values = self.model.forward(
            skill_ids, correct_labels, time_intervals, target_skills, mask
        )

        # 获取目标知识点的预测
        target_predictions = torch.gather(
            predictions, 2, target_skills.unsqueeze(-1)
        ).squeeze(-1)

        # 计算损失
        loss = self.compute_loss(target_predictions, target_labels, mask, tau_values)

        # 反向传播
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        return loss.item()
    
    def evaluate(self, dataloader):
        """评估模型"""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        all_masks = []
        
        with torch.no_grad():
            for batch in dataloader:
                skill_ids = batch['skill_ids'].to(self.device)
                correct_labels = batch['correct_labels'].to(self.device)
                time_intervals = batch['time_intervals'].to(self.device)
                target_skills = batch['target_skills'].to(self.device)
                target_labels = batch['target_labels'].to(self.device)
                mask = batch['mask'].to(self.device)
                
                # 前向传播
                predictions, _, tau_values = self.model.forward(
                    skill_ids, correct_labels, time_intervals, target_skills, mask
                )
                
                # 获取目标知识点的预测
                target_predictions = torch.gather(
                    predictions, 2, target_skills.unsqueeze(-1)
                ).squeeze(-1)
                
                # 计算损失
                loss = self.compute_loss(target_predictions, target_labels, mask, tau_values)
                total_loss += loss.item()
                
                # 收集预测结果
                all_preds.append(target_predictions.cpu())
                all_labels.append(target_labels.cpu())
                all_masks.append(mask.cpu())
        
        # 合并所有批次
        all_preds = torch.cat(all_preds, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        all_masks = torch.cat(all_masks, dim=0)
        
        avg_loss = total_loss / len(dataloader)
        
        return avg_loss, all_preds, all_labels, all_masks
