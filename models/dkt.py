"""
深度知识追踪模型 (DKT)
基于LSTM的序列建模方法
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class DKTModel(nn.Module):
    """
    深度知识追踪模型
    
    输入: 知识点ID和答题正确性的嵌入表示
    输出: 下一题的正确概率预测
    """
    
    def __init__(self, num_skills, embed_dim=128, hidden_dim=128, 
                 num_layers=1, dropout=0.2):
        """
        参数:
            num_skills: 知识点数量
            embed_dim: 嵌入维度
            hidden_dim: LSTM隐藏层维度
            num_layers: LSTM层数
            dropout: Dropout比率
        """
        super(DKTModel, self).__init__()
        
        self.num_skills = num_skills
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        
        # 输入嵌入: 将(知识点ID, 答题正确性)对映射为向量
        # 每个知识点有两种状态: 答对(1)和答错(0)
        self.embedding = nn.Embedding(num_skills * 2, embed_dim)
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
        
        # 输出层: 预测每个知识点的掌握概率
        self.output_layer = nn.Linear(hidden_dim, num_skills)
        
    def forward(self, skill_ids, correct_labels, mask=None):
        """
        前向传播
        
        参数:
            skill_ids: 知识点ID序列 [batch_size, seq_len]
            correct_labels: 答题正确性序列 [batch_size, seq_len]
            mask: 掩码 [batch_size, seq_len]
            
        返回:
            predictions: 预测概率 [batch_size, seq_len, num_skills]
            hidden: LSTM隐藏状态
        """
        batch_size, seq_len = skill_ids.size()
        
        # 将知识点ID和答题正确性组合为输入索引
        # 索引 = skill_id * 2 + correct
        input_indices = skill_ids * 2 + correct_labels.long()
        
        # 嵌入层
        embedded = self.embedding(input_indices)  # [batch_size, seq_len, embed_dim]
        embedded = self.dropout(embedded)
        
        # LSTM前向传播
        lstm_out, hidden = self.lstm(embedded)  # lstm_out: [batch_size, seq_len, hidden_dim]
        lstm_out = self.dropout(lstm_out)
        
        # 输出层: 预测每个知识点的掌握概率
        predictions = torch.sigmoid(self.output_layer(lstm_out))  # [batch_size, seq_len, num_skills]
        
        return predictions, hidden
    
    def get_predictions_for_skills(self, predictions, target_skills):
        """
        获取目标知识点的预测概率
        
        参数:
            predictions: 所有知识点的预测概率 [batch_size, seq_len, num_skills]
            target_skills: 目标知识点ID [batch_size, seq_len]
            
        返回:
            target_predictions: 目标知识点的预测概率 [batch_size, seq_len]
        """
        batch_size, seq_len = target_skills.size()
        
        # 使用gather获取目标知识点的预测概率
        target_predictions = torch.gather(
            predictions, 
            2, 
            target_skills.unsqueeze(-1)
        ).squeeze(-1)
        
        return target_predictions
    
    def predict_next(self, skill_ids, correct_labels, target_skills, mask=None):
        """
        预测下一题的正确概率
        
        参数:
            skill_ids: 知识点ID序列 [batch_size, seq_len]
            correct_labels: 答题正确性序列 [batch_size, seq_len]
            target_skills: 目标知识点ID [batch_size, seq_len]
            mask: 掩码 [batch_size, seq_len]
            
        返回:
            predictions: 目标知识点的预测概率 [batch_size, seq_len]
        """
        # 获取所有知识点的预测
        all_predictions, _ = self.forward(skill_ids, correct_labels, mask)
        
        # 获取目标知识点的预测
        target_predictions = self.get_predictions_for_skills(all_predictions, target_skills)
        
        return target_predictions


class DKTTrainer:
    """DKT模型训练器"""
    
    def __init__(self, model, device, lr=0.001, weight_decay=1e-5):
        self.model = model
        self.device = device
        self.criterion = nn.BCELoss(reduction='none')
        self.optimizer = torch.optim.Adam(
            model.parameters(), 
            lr=lr, 
            weight_decay=weight_decay
        )
        
    def compute_loss(self, predictions, labels, mask):
        """计算带掩码的损失"""
        loss = self.criterion(predictions, labels.float())
        masked_loss = (loss * mask).sum() / (mask.sum() + 1e-8)
        return masked_loss
    
    def train_step(self, batch):
        """单步训练"""
        self.model.train()
        self.optimizer.zero_grad()
        
        skill_ids = batch['skill_ids'].to(self.device)
        correct_labels = batch['correct_labels'].to(self.device)
        target_skills = batch['target_skills'].to(self.device)
        target_labels = batch['target_labels'].to(self.device)
        mask = batch['mask'].to(self.device)
        
        # 前向传播
        predictions = self.model.predict_next(skill_ids, correct_labels, target_skills, mask)
        
        # 计算损失
        loss = self.compute_loss(predictions, target_labels, mask)
        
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
                target_skills = batch['target_skills'].to(self.device)
                target_labels = batch['target_labels'].to(self.device)
                mask = batch['mask'].to(self.device)
                
                # 前向传播
                predictions = self.model.predict_next(skill_ids, correct_labels, target_skills, mask)
                
                # 计算损失
                loss = self.compute_loss(predictions, target_labels, mask)
                total_loss += loss.item()
                
                # 收集预测结果
                all_preds.append(predictions.cpu())
                all_labels.append(target_labels.cpu())
                all_masks.append(mask.cpu())
        
        # 合并所有批次
        all_preds = torch.cat(all_preds, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        all_masks = torch.cat(all_masks, dim=0)
        
        avg_loss = total_loss / len(dataloader)
        
        return avg_loss, all_preds, all_labels, all_masks
