"""
数据加载与预处理模块
"""
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
from torch.utils.data import Dataset, DataLoader
import torch

class KTDataPreprocessor:
    """知识追踪数据预处理器"""
    
    def __init__(self, max_seq_len=200, min_seq_len=5):
        self.max_seq_len = max_seq_len
        self.min_seq_len = min_seq_len
        self.skill_to_id = {}
        self.id_to_skill = {}
        self.num_skills = 0
        
    def load_data(self, data_path):
        """加载原始数据"""
        df = pd.read_csv(data_path)
        return df
    
    def preprocess(self, df):
        """预处理数据"""
        # 转换时间戳
        df['start_time'] = pd.to_datetime(df['start_time'])
        
        # 使用type作为知识点 (根据README说明)
        df['skill_id'] = df['type']
        
        # 构建知识点映射
        unique_skills = df['skill_id'].unique()
        self.skill_to_id = {skill: idx for idx, skill in enumerate(unique_skills)}
        self.id_to_skill = {idx: skill for skill, idx in self.skill_to_id.items()}
        self.num_skills = len(unique_skills)
        
        # 转换skill_id为数字
        df['skill_id_num'] = df['skill_id'].map(self.skill_to_id)
        
        # 确保correct是整数
        df['correct'] = df['correct'].astype(int)
        
        return df
    
    def create_sequences(self, df):
        """为每个学生创建交互序列"""
        sequences = []
        
        for user_id, user_df in df.groupby('user_id'):
            user_df = user_df.sort_values('start_time')
            
            if len(user_df) < self.min_seq_len:
                continue
            
            # 提取序列
            skill_ids = user_df['skill_id_num'].values
            corrects = user_df['correct'].values
            timestamps = user_df['start_time'].values
            skill_types = user_df['type'].values  # 原始知识点类型
            
            # 计算同一知识点的时间间隔 (天) - F-DKT遗忘机制
            time_intervals = np.zeros(len(timestamps))
            last_practice_time = {}  # 记录每个知识点上次练习的时间
            
            for i in range(len(timestamps)):
                skill_type = skill_types[i]
                current_time = timestamps[i]
                
                if skill_type in last_practice_time:
                    # 计算与上次练习该知识点的时间差
                    delta = (current_time - last_practice_time[skill_type]).astype('timedelta64[s]').astype(float)
                    time_intervals[i] = delta / (24 * 3600)  # 转换为天
                else:
                    # 第一次练习该知识点，设为0（或可以设为一个较大的值表示很久没练）
                    time_intervals[i] = 0.0
                
                # 更新该知识点的最后练习时间
                last_practice_time[skill_type] = current_time
            
            # 分割长序列
            for start_idx in range(0, len(skill_ids), self.max_seq_len):
                end_idx = min(start_idx + self.max_seq_len, len(skill_ids))
                
                seq_skills = skill_ids[start_idx:end_idx]
                seq_corrects = corrects[start_idx:end_idx]
                seq_time_intervals = time_intervals[start_idx:end_idx]
                
                if len(seq_skills) >= self.min_seq_len:
                    sequences.append({
                        'user_id': user_id,
                        'skill_ids': seq_skills,
                        'correct_labels': seq_corrects,
                        'time_intervals': seq_time_intervals,
                        'length': len(seq_skills)
                    })
        
        return sequences
    
    def split_data(self, sequences, train_ratio=0.7, val_ratio=0.15):
        """划分训练集、验证集、测试集"""
        np.random.shuffle(sequences)
        
        n_total = len(sequences)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        train_seqs = sequences[:n_train]
        val_seqs = sequences[n_train:n_train + n_val]
        test_seqs = sequences[n_train + n_val:]
        
        return train_seqs, val_seqs, test_seqs
    
    def save_cache(self, cache_path):
        """保存预处理结果"""
        cache = {
            'skill_to_id': self.skill_to_id,
            'id_to_skill': self.id_to_skill,
            'num_skills': self.num_skills
        }
        with open(cache_path, 'wb') as f:
            pickle.dump(cache, f)
    
    def load_cache(self, cache_path):
        """加载预处理缓存"""
        with open(cache_path, 'rb') as f:
            cache = pickle.load(f)
        self.skill_to_id = cache['skill_to_id']
        self.id_to_skill = cache['id_to_skill']
        self.num_skills = cache['num_skills']


class KTDataset(Dataset):
    """知识追踪数据集"""
    
    def __init__(self, sequences, max_seq_len=200):
        self.sequences = sequences
        self.max_seq_len = max_seq_len
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        
        skill_ids = seq['skill_ids']
        correct_labels = seq['correct_labels']
        time_intervals = seq['time_intervals']
        length = len(skill_ids)
        
        # 填充或截断
        if length < self.max_seq_len:
            pad_len = self.max_seq_len - length
            skill_ids = np.concatenate([skill_ids, np.zeros(pad_len)])
            correct_labels = np.concatenate([correct_labels, np.zeros(pad_len)])
            time_intervals = np.concatenate([time_intervals, np.zeros(pad_len)])
            mask = np.concatenate([np.ones(length), np.zeros(pad_len)])
        else:
            skill_ids = skill_ids[:self.max_seq_len]
            correct_labels = correct_labels[:self.max_seq_len]
            time_intervals = time_intervals[:self.max_seq_len]
            mask = np.ones(self.max_seq_len)
        
        # 构建目标: 预测下一个知识点
        target_skills = np.roll(skill_ids, -1)
        target_skills[-1] = 0
        target_labels = np.roll(correct_labels, -1)
        target_labels[-1] = 0
        
        return {
            'skill_ids': torch.LongTensor(skill_ids.copy()),
            'correct_labels': torch.LongTensor(correct_labels.copy()),
            'time_intervals': torch.FloatTensor(time_intervals.copy()),
            'target_skills': torch.LongTensor(target_skills.copy()),
            'target_labels': torch.FloatTensor(target_labels.copy()),
            'mask': torch.FloatTensor(mask.copy())
        }


def load_and_preprocess_data(config):
    """加载和预处理数据的完整流程"""
    preprocessor = KTDataPreprocessor(
        max_seq_len=config.MAX_SEQ_LEN,
        min_seq_len=config.MIN_SEQ_LEN
    )
    
    # 检查缓存
    if os.path.exists(config.PREPROCESSED_CACHE):
        print("加载预处理缓存...")
        preprocessor.load_cache(config.PREPROCESSED_CACHE)
        
        # 加载序列数据
        cache_dir = os.path.dirname(config.PREPROCESSED_CACHE)
        with open(os.path.join(cache_dir, 'sequences.pkl'), 'rb') as f:
            data = pickle.load(f)
        train_seqs = data['train']
        val_seqs = data['val']
        test_seqs = data['test']
    else:
        print("预处理数据...")
        df = preprocessor.load_data(config.DATA_PATH)
        df = preprocessor.preprocess(df)
        sequences = preprocessor.create_sequences(df)
        train_seqs, val_seqs, test_seqs = preprocessor.split_data(
            sequences, config.TRAIN_RATIO, config.VAL_RATIO
        )
        
        # 保存缓存
        preprocessor.save_cache(config.PREPROCESSED_CACHE)
        cache_dir = os.path.dirname(config.PREPROCESSED_CACHE)
        with open(os.path.join(cache_dir, 'sequences.pkl'), 'wb') as f:
            pickle.dump({'train': train_seqs, 'val': val_seqs, 'test': test_seqs}, f)
    
    # 创建数据集
    train_dataset = KTDataset(train_seqs, config.MAX_SEQ_LEN)
    val_dataset = KTDataset(val_seqs, config.MAX_SEQ_LEN)
    test_dataset = KTDataset(test_seqs, config.MAX_SEQ_LEN)
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE)
    
    return train_loader, val_loader, test_loader, preprocessor.num_skills
