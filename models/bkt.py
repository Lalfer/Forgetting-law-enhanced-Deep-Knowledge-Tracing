"""
贝叶斯知识追踪模型 (BKT)
经典的概率图模型，作为传统方法的基线对比
"""
import numpy as np
import torch
from collections import defaultdict

class BKTModel:
    """
    贝叶斯知识追踪模型
    
    使用经典BKT模型，包含四个核心参数:
    - P(L0): 初始掌握概率
    - P(T): 学习概率 (从未掌握到掌握)
    - P(G): 猜测概率 (未掌握但答对)
    - P(S): 失误概率 (掌握但答错)
    """
    
    def __init__(self, num_skills, learning_rate=0.01):
        self.num_skills = num_skills
        self.learning_rate = learning_rate
        
        # 为每个知识点初始化BKT参数
        self.params = {}
        for skill_id in range(num_skills):
            self.params[skill_id] = {
                'p_l0': 0.3,
                'p_t': 0.1,
                'p_g': 0.2,
                'p_s': 0.1
            }
        
        self.student_states = {}
    
    def predict(self, skill_id, student_id=None):
        """预测学生在当前知识点的答对概率"""
        if skill_id not in self.params:
            return 0.5
        
        params = self.params[skill_id]
        
        if student_id is not None and student_id in self.student_states:
            if skill_id in self.student_states[student_id]:
                p_known = self.student_states[student_id][skill_id]
            else:
                p_known = params['p_l0']
                self.student_states[student_id][skill_id] = p_known
        else:
            p_known = params['p_l0']
        
        p_correct = p_known * (1 - params['p_s']) + (1 - p_known) * params['p_g']
        return p_correct
    
    def update(self, skill_id, correct, student_id=None):
        """根据学生的答题结果更新知识状态"""
        if skill_id not in self.params:
            return
        
        params = self.params[skill_id]
        
        if student_id is not None:
            if student_id not in self.student_states:
                self.student_states[student_id] = {}
            if skill_id not in self.student_states[student_id]:
                self.student_states[student_id][skill_id] = params['p_l0']
            p_known = self.student_states[student_id][skill_id]
        else:
            p_known = params['p_l0']
        
        if correct:
            numerator = p_known * (1 - params['p_s'])
            denominator = numerator + (1 - p_known) * params['p_g']
        else:
            numerator = p_known * params['p_s']
            denominator = numerator + (1 - p_known) * (1 - params['p_g'])
        
        p_known_posterior = numerator / (denominator + 1e-10)
        p_known_new = p_known_posterior + (1 - p_known_posterior) * params['p_t']
        
        if student_id is not None:
            self.student_states[student_id][skill_id] = p_known_new
        
        return p_known_new
    
    def fit(self, sequences, skill_sequences, correct_sequences):
        """使用统计方法训练BKT参数"""
        skill_data = defaultdict(lambda: {'correct': [], 'transitions': []})
        
        for student_seq, skill_seq, correct_seq in zip(sequences, skill_sequences, correct_sequences):
            prev_skill = None
            for student_id, skill_id, correct in zip(student_seq, skill_seq, correct_seq):
                skill_data[skill_id]['correct'].append(correct)
                if prev_skill == skill_id:
                    skill_data[skill_id]['transitions'].append(correct)
                prev_skill = skill_id
        
        for skill_id, data in skill_data.items():
            if len(data['correct']) == 0:
                continue
            
            correct_array = np.array(data['correct'])
            self.params[skill_id]['p_l0'] = np.clip(
                np.mean(correct_array[:min(10, len(correct_array))]), 0.1, 0.9
            )
            
            if len(data['transitions']) > 1:
                transitions = np.array(data['transitions'])
                self.params[skill_id]['p_t'] = np.clip(
                    np.mean(transitions[1:] > transitions[:-1]), 0.01, 0.5
                )
            
            sorted_correct = np.sort(correct_array)
            self.params[skill_id]['p_g'] = np.clip(
                np.mean(sorted_correct[:len(sorted_correct)//3]), 0.05, 0.4
            )
            self.params[skill_id]['p_s'] = np.clip(
                1 - np.mean(sorted_correct[-len(sorted_correct)//3:]), 0.05, 0.4
            )
    
    def predict_sequence(self, skill_seq, correct_seq, student_id=None):
        """预测一个序列中每个位置的答对概率"""
        predictions = []
        
        if student_id is not None and student_id in self.student_states:
            del self.student_states[student_id]
        
        for skill_id, correct in zip(skill_seq, correct_seq):
            p_correct = self.predict(skill_id, student_id)
            predictions.append(p_correct)
            self.update(skill_id, correct, student_id)
        
        return np.array(predictions)


class BKTTrainer:
    """BKT模型训练器"""
    
    def __init__(self, model, device='cpu'):
        self.model = model
        self.device = device
    
    def train(self, train_data):
        """训练BKT模型"""
        sequences = []
        skill_sequences = []
        correct_sequences = []
        
        for batch in train_data:
            batch_size = batch['skill_ids'].size(0)
            for i in range(batch_size):
                skill_seq = batch['skill_ids'][i].cpu().numpy()
                correct_seq = batch['correct_labels'][i].cpu().numpy()
                mask = batch['mask'][i].cpu().numpy()
                
                valid_len = int(mask.sum())
                skill_seq = skill_seq[:valid_len]
                correct_seq = correct_seq[:valid_len]
                
                student_seq = [i] * valid_len
                sequences.append(student_seq)
                skill_sequences.append(skill_seq)
                correct_sequences.append(correct_seq)
        
        self.model.fit(sequences, skill_sequences, correct_sequences)
        return 0.0
    
    def evaluate(self, dataloader):
        """评估模型"""
        all_preds = []
        all_labels = []
        all_masks = []
        
        for batch_idx, batch in enumerate(dataloader):
            batch_size = batch['skill_ids'].size(0)
            
            for i in range(batch_size):
                skill_seq = batch['skill_ids'][i].cpu().numpy()
                correct_seq = batch['correct_labels'][i].cpu().numpy()
                mask = batch['mask'][i].cpu().numpy()
                
                valid_len = int(mask.sum())
                skill_seq = skill_seq[:valid_len]
                correct_seq = correct_seq[:valid_len]
                
                predictions = self.model.predict_sequence(skill_seq, correct_seq, student_id=i)
                
                padded_preds = np.zeros(len(mask))
                padded_preds[:valid_len] = predictions
                
                all_preds.append(torch.tensor(padded_preds))
                all_labels.append(batch['target_labels'][i])
                all_masks.append(batch['mask'][i])
        
        all_preds = torch.stack(all_preds)
        all_labels = torch.stack(all_labels)
        all_masks = torch.stack(all_masks)
        
        return 0.0, all_preds, all_labels, all_masks
