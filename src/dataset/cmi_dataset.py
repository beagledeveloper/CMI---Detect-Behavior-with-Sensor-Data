import random

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

import torch
from torch.utils.data import Dataset

class Train_Dataset(Dataset):
    def __init__(self, df, sequence_ids, gestures_to_classes, config, features=['acc_x', 'acc_y', 'acc_z', 'rot_w', 'rot_x', 'rot_y', 'rot_z']):
        self.df = df
        self.sequence_ids = sequence_ids
        self.features = features
        self.sequence_size = config['model']['sequence_size']
        self.gestures_to_classes = gestures_to_classes
        self.config = config
        
    def __len__(self):
        return len(self.sequence_ids)
    
    def create_sequence(self, idx):
        # 該当するシーケンスを取り出す
        sequence_id = self.sequence_ids[idx]
        df = self.df[self.df["sequence_id"] == sequence_id]

        # 標準化
        df_std = df.copy()
        for feature in self.features:
            mean = df[feature].mean(skipna=True)
            std = df[feature].std(skipna=True, ddof=0)  # 母標準偏差
            df_std[feature] = (df[feature] - mean) / std  # NaNはそのまま残る

        # 欠損値補完
        df_std[self.features] = df_std[self.features].ffill().bfill().fillna(0)

        # Torch.Tensorに変換
        data = df_std[self.features].to_numpy()
        n_rows = data.shape[0]
        if n_rows >= self.sequence_size:
            if self.config['random_crop']['use'] and self.config['random_crop']['p'] <= random.uniform(0.0, 1.0):
                start = random.randint(0, n_rows - self.sequence_size)
                data = data[start:start + self.sequence_size]
            else:
                data = data[-self.sequence_size:]
        else:
            padding = np.zeros((self.sequence_size-n_rows, len(self.features)), dtype=np.float32)
            data = np.vstack([padding, data])

        # Augmentationの適用
        # gaussian Noise付与
        if self.config['gaussian_noise']['use'] and self.config['gaussian_noise']['p'] <= random.uniform(0.0, 1.0):
            data = data + np.random.normal(0, self.config['gaussian_noise']['sigma'], size=data.shape)
        
        return data, self.gestures_to_classes[df.iloc[0]['gesture']]

    def __getitem__(self, idx):
        # 該当するシーケンスを取り出す
        data, label = self.create_sequence(idx)
        # One-Hotラベルの作成
        labels = [0] * len(self.gestures_to_classes)
        labels[label] = 1

        # MixUpの使用
        if self.config['mixup']['use'] and self.config['mixup']['p'] <= random.uniform(0.0, 1.0):
            while True:
                tmp_idx = random.randint(0, len(self.sequence_ids) - 1)
                if tmp_idx != idx:
                    break
            lam = np.random.beta(self.config['mixup']['alpha'], self.config['mixup']['alpha'])
            tmp_data, tmp_label = self.create_sequence(tmp_idx)

            data = lam * data + (1-lam) * tmp_data
            labels[label] = lam
            labels[tmp_label] = 1-lam

        return torch.tensor(data, dtype=torch.float32), torch.tensor(labels, dtype=torch.float32)
    
class Val_Dataset(Dataset):
    def __init__(self, df, sequence_ids, gestures_to_classes, config, features=['acc_x', 'acc_y', 'acc_z', 'rot_w', 'rot_x', 'rot_y', 'rot_z']):
        self.df = df
        self.sequence_ids = sequence_ids
        self.features = features
        self.sequence_size = config['model']['sequence_size']
        self.gestures_to_classes = gestures_to_classes
        self.config = config
        
    def __len__(self):
        return len(self.sequence_ids)
    
    def create_sequence(self, idx):
        # 該当するシーケンスを取り出す
        sequence_id = self.sequence_ids[idx]
        df = self.df[self.df["sequence_id"] == sequence_id]

        # 標準化
        df_std = df.copy()
        for feature in self.features:
            mean = df[feature].mean(skipna=True)
            std = df[feature].std(skipna=True, ddof=0)  # 母標準偏差
            df_std[feature] = (df[feature] - mean) / std  # NaNはそのまま残る

        # 欠損値補完
        df_std[self.features] = df_std[self.features].ffill().bfill().fillna(0)

        # Torch.Tensorに変換
        data = df_std[self.features].to_numpy()
        n_rows = data.shape[0]
        if n_rows >= self.sequence_size:
            data = data[-self.sequence_size:]
        else:
            padding = np.zeros((self.sequence_size-n_rows, len(self.features)), dtype=np.float32)
            data = np.vstack([padding, data])
        
        return data, self.gestures_to_classes[df.iloc[0]['gesture']]

    def __getitem__(self, idx):
        # 該当するシーケンスを取り出す
        data, label = self.create_sequence(idx)

        return torch.tensor(data, dtype=torch.float32), torch.tensor(label, dtype=torch.float32)