import random
import copy

import pandas as pd
import numpy as np
from scipy.spatial.transform import Rotation as R
from sklearn.preprocessing import StandardScaler

from tqdm import tqdm

import torch
from torch.utils.data import Dataset

def remove_gravity_from_acc(acc_data, rot_data):

    if isinstance(acc_data, pd.DataFrame):
        acc_values = acc_data[['acc_x', 'acc_y', 'acc_z']].values
    else:
        acc_values = acc_data

    if isinstance(rot_data, pd.DataFrame):
        quat_values = rot_data[['rot_x', 'rot_y', 'rot_z', 'rot_w']].values
    else:
        quat_values = rot_data

    num_samples = acc_values.shape[0]
    linear_accel = np.zeros_like(acc_values)
    
    gravity_world = np.array([0, 0, 9.81])

    for i in range(num_samples):
        if np.all(np.isnan(quat_values[i])) or np.all(np.isclose(quat_values[i], 0)):
            linear_accel[i, :] = acc_values[i, :] 
            continue

        try:
            rotation = R.from_quat(quat_values[i])
            gravity_sensor_frame = rotation.apply(gravity_world, inverse=True)
            linear_accel[i, :] = acc_values[i, :] - gravity_sensor_frame
        except ValueError:
             linear_accel[i, :] = acc_values[i, :]
             
    return linear_accel

def calculate_angular_velocity_from_quat(rot_data, time_delta=1/200): # Assuming 200Hz sampling rate
    if isinstance(rot_data, pd.DataFrame):
        quat_values = rot_data[['rot_x', 'rot_y', 'rot_z', 'rot_w']].values
    else:
        quat_values = rot_data

    num_samples = quat_values.shape[0]
    angular_vel = np.zeros((num_samples, 3))

    for i in range(num_samples - 1):
        q_t = quat_values[i]
        q_t_plus_dt = quat_values[i+1]

        if np.all(np.isnan(q_t)) or np.all(np.isclose(q_t, 0)) or \
           np.all(np.isnan(q_t_plus_dt)) or np.all(np.isclose(q_t_plus_dt, 0)):
            continue

        try:
            rot_t = R.from_quat(q_t)
            rot_t_plus_dt = R.from_quat(q_t_plus_dt)

            # Calculate the relative rotation
            delta_rot = rot_t.inv() * rot_t_plus_dt
            
            # Convert delta rotation to angular velocity vector
            # The rotation vector (Euler axis * angle) scaled by 1/dt
            # is a good approximation for small delta_rot
            angular_vel[i, :] = delta_rot.as_rotvec() / time_delta
        except ValueError:
            # If quaternion is invalid, angular velocity remains zero
            pass
            
    return angular_vel

def calculate_angular_distance(rot_data):
    if isinstance(rot_data, pd.DataFrame):
        quat_values = rot_data[['rot_x', 'rot_y', 'rot_z', 'rot_w']].values
    else:
        quat_values = rot_data

    num_samples = quat_values.shape[0]
    angular_dist = np.zeros(num_samples)

    for i in range(num_samples - 1):
        q1 = quat_values[i]
        q2 = quat_values[i+1]

        if np.all(np.isnan(q1)) or np.all(np.isclose(q1, 0)) or \
           np.all(np.isnan(q2)) or np.all(np.isclose(q2, 0)):
            angular_dist[i] = 0 # Или np.nan, в зависимости от желаемого поведения
            continue
        try:
            # Преобразование кватернионов в объекты Rotation
            r1 = R.from_quat(q1)
            r2 = R.from_quat(q2)

            # Вычисление углового расстояния: 2 * arccos(|real(p * q*)|)
            # где p* - сопряженный кватернион q
            # В scipy.spatial.transform.Rotation, r1.inv() * r2 дает относительное вращение.
            # Угол этого относительного вращения - это и есть угловое расстояние.
            relative_rotation = r1.inv() * r2
            
            # Угол rotation vector соответствует угловому расстоянию
            # Норма rotation vector - это угол в радианах
            angle = np.linalg.norm(relative_rotation.as_rotvec())
            angular_dist[i] = angle
        except ValueError:
            angular_dist[i] = 0 # В случае недействительных кватернионов
            pass
            
    return angular_dist

def quat_to_euler(q):
    w, x, y, z = q / np.linalg.norm(q)   # 念のため正規化
    roll  = np.arctan2(2*(w*x + y*z), 1 - 2*(x**2 + y**2))
    pitch = np.arcsin (2*(w*y - z*x))
    yaw   = np.arctan2(2*(w*z + x*y), 1 - 2*(y**2 + z**2))
    return np.degrees([yaw, pitch, roll])   # ←[ヨー,ピッチ,ロール] を度数法で返す

def quat_to_axis_angle(q):
    w, x, y, z = q / np.linalg.norm(q)
    theta = 2 * np.arccos(w)
    s = np.sqrt(1 - w*w)
    axis = np.array([x, y, z]) / (s if s > 1e-8 else 1.0)
    return axis, np.degrees(theta)

def feature_engineering(df):
    df['acc_mag'] = np.sqrt(df['acc_x']**2 + df['acc_y']**2 + df['acc_z']**2)
    df['rot_angle'] = 2 * np.arccos(df['rot_w'].clip(-1, 1))
    df['acc_mag_jerk'] = df['acc_mag'].diff().fillna(0)
    df['rot_angle_vel'] = df['rot_angle'].diff().fillna(0)

    acc_cols_for_gravity_removal = ['acc_x', 'acc_y', 'acc_z']
    rot_cols_for_gravity_removal = ['rot_x', 'rot_y', 'rot_z', 'rot_w']

    acc_data_seq = df[acc_cols_for_gravity_removal]
    rot_data_seq = df[rot_cols_for_gravity_removal]
    linear_accel_seq_arr = remove_gravity_from_acc(acc_data_seq, rot_data_seq)
    
    df['linear_acc_x'] = linear_accel_seq_arr[:, 0]
    df['linear_acc_y'] = linear_accel_seq_arr[:, 1]
    df['linear_acc_z'] = linear_accel_seq_arr[:, 2]

    df['linear_acc_mag'] = np.sqrt(df['linear_acc_x']**2 + df['linear_acc_y']**2 + df['linear_acc_z']**2)
    df['linear_acc_mag_jerk'] = df['linear_acc_mag'].diff().fillna(0)

    angular_vel = calculate_angular_velocity_from_quat(df)
    df['angular_vel_x'], df['angular_vel_y'], df['angular_vel_z'] = angular_vel[:, 0], angular_vel[:, 1], angular_vel[:, 2]
    df['angular_distance'] = calculate_angular_distance(df)

    # 各軸回り
    sin_half_theta = np.sqrt(1 - df['rot_w']**2).replace(0, np.nan)  # 0 で割らないよう NaN
    df['axis_x'] = df['rot_x'] / sin_half_theta
    df['axis_y'] = df['rot_y'] / sin_half_theta
    df['axis_z'] = df['rot_z'] / sin_half_theta

    # roll pitch yaw
    # 例: rot_x, rot_y, rot_z, rot_w 列を持つ DataFrame df
    cols = ['rot_x', 'rot_y', 'rot_z', 'rot_w']
    norm_cols = ['norm_rot_x', 'norm_rot_y', 'norm_rot_z', 'norm_rot_w']

    # 1) クォータニオンを正規化
    norm = np.linalg.norm(df[cols], axis=1)
    df[norm_cols] = df[cols].div(norm, axis=0)

    # 2) ロール・ピッチ・ヨー（ラジアン）を計算
    x, y, z, w = [df[c] for c in norm_cols]

    df['roll_rad'] = np.arctan2( 2*(w*x + y*z), 1 - 2*(x**2 + y**2) )

    df['pitch_rad'] = np.arcsin(
        np.clip( 2*(w*y - z*x), -1.0, 1.0 )
    )

    df['yaw_rad'] = np.arctan2( 2*(w*z + x*y), 1 - 2*(y**2 + z**2) )

    df['axis_x_vel'] = df['axis_x'].diff().fillna(0)
    df['axis_y_vel'] = df['axis_y'].diff().fillna(0)
    df['axis_z_vel'] = df['axis_z'].diff().fillna(0)

    df['roll_rad_vel'] = df['roll_rad'].diff().fillna(0)
    df['pitch_rad_vel'] = df['pitch_rad'].diff().fillna(0)
    df['yaw_rad_vel'] = df['yaw_rad'].diff().fillna(0)

    return df

def min_max_norm(df):
    df['rot_x'] = (df['rot_x'] + 1) / 2
    df['rot_y'] = (df['rot_y'] + 1) / 2
    df['rot_z'] = (df['rot_z'] + 1) / 2

    df['rot_angle'] = df['rot_angle'] / np.pi
    df['rot_angle_vel'] = (df['rot_angle_vel'] + np.pi) / (2*np.pi)
    df['angular_distance'] = df['angular_distance']/np.pi

    df['axis_x'] = (df['axis_x'] + 1) / 2
    df['axis_y'] = (df['axis_y'] + 1) / 2
    df['axis_z'] = (df['axis_z'] + 1) / 2

    df['roll_rad'] = (df['roll_rad'] + np.pi) / (2*np.pi)
    df['pitch_rad'] = (df['pitch_rad'] + np.pi/2) / np.pi
    df['yaw_rad'] = (df['yaw_rad'] + np.pi) / (2*np.pi)

    df['roll_rad_vel'] = (df['roll_rad_vel'] + 2*np.pi) / (4*np.pi)
    df['pitch_rad_vel'] = (df['pitch_rad_vel']+np.pi) / (2*np.pi)
    df['yaw_rad_vel'] = (df['yaw_rad_vel']+2*np.pi) / (4*np.pi)

def make_blocks(board_size=8, width=2, tof_id=1):
    blocks = []
    for r in range(0, board_size, width):
        for c in range(0, board_size, width):
            block = list()
            for dr in range(width):
                for dc in range(width):
                    idx = (r + dr) * board_size + (c + dc)
                    block.append(f'tof_{tof_id}_v{idx}')
            blocks.append(block)

    return blocks

# def tof_feature_engineering(df, tof_id, feature_id, config, tof_block_features):
#     tof_features = []

#     base = df[tof_block_features]
#     prefix = f"tof_{tof_id}_{feature_id}"

#     agg = []
#     quantile = []
#     if config['tof']['min']:
#         agg.append('min')
#         tof_features.append(f'tof_{tof_id}_{feature_id}_min')
#     if config['tof']['max']:
#         agg.append('min')
#         tof_features.append(f'tof_{tof_id}_{feature_id}_max')
#     if config['tof']['mean']:
#         agg.append('min')
#         tof_features.append(f'tof_{tof_id}_{feature_id}_mean')
#     if config['tof']['median']:
#         agg.append('min')
#         tof_features.append(f'tof_{tof_id}_{feature_id}_median')
#     if config['tof']['std']:
#         agg.append('min')
#         tof_features.append(f'tof_{tof_id}_{feature_id}_std')
#     if config['tof']['q25']:
#         quantile.append(0.25)
#         tof_features.append(f'tof_{tof_id}_{feature_id}_q25')
#     if config['tof']['q75']:
#         quantile.append(0.75)
#         tof_features.append(f'tof_{tof_id}_{feature_id}_q75')
    
#     if len(agg) != 0:
#         # まとめて作る（pandas版）
#         stats = base.agg(['min','max','mean','median','std'], axis=1)
#         stats.columns = [f'{prefix}_{c}' for c in stats.columns]
#         df = pd.concat([df, stats], axis=1)
#     if len(quantile) != 0:
#         q = base.quantile([0.25, 0.75], axis=1).T
#         q.columns = [f'{prefix}_q25', f'{prefix}_q75']
#         df = pd.concat([df, q], axis=1)

#     return tof_features


def tof_feature_engineering(df, tof_id, feature_id, config, tof_block_features):
    tof_features = []
    if config['tof']['min']:
        df[f'tof_{tof_id}_{feature_id}_min'] = df[tof_block_features].min(axis=1)
        tof_features.append(f'tof_{tof_id}_{feature_id}_min')
    if config['tof']['max']:
        df[f'tof_{tof_id}_{feature_id}_max'] = df[tof_block_features].max(axis=1)
        tof_features.append(f'tof_{tof_id}_{feature_id}_max')
    if config['tof']['mean']:
        df[f'tof_{tof_id}_{feature_id}_mean'] = df[tof_block_features].mean(axis=1)
        tof_features.append(f'tof_{tof_id}_{feature_id}_mean')
    if config['tof']['median']:
        df[f'tof_{tof_id}_{feature_id}_median'] = df[tof_block_features].median(axis=1)
        tof_features.append(f'tof_{tof_id}_{feature_id}_median')
    if config['tof']['std']:
        df[f'tof_{tof_id}_{feature_id}_std'] = df[tof_block_features].std(axis=1)
        tof_features.append(f'tof_{tof_id}_{feature_id}_std')
    if config['tof']['q25']:
        df[f'tof_{tof_id}_{feature_id}_q25'] = df[tof_block_features].quantile(0.25, axis=1)
        tof_features.append(f'tof_{tof_id}_{feature_id}_q25')
    if config['tof']['q75']:
        df[f'tof_{tof_id}_{feature_id}_q75'] = df[tof_block_features].quantile(0.75, axis=1)
        tof_features.append(f'tof_{tof_id}_{feature_id}_q75')
    return tof_features


class Train_Dataset(Dataset):
    def __init__(self, df, sequence_ids, gestures_to_classes, config):
        self.sequence_ids = sequence_ids
        self.features = copy.deepcopy(config['imu_features'])
        self.imu_features = copy.deepcopy(config['imu_features'])
        self.sequence_size = config['model']['sequence_size']
        self.gestures_to_classes = gestures_to_classes
        self.config = config
        self.tof_blocks = config['tof_blocks']

        self.tof_features = [f'tof_{i}_v{j}' for i in range(1, 6) for j in range(64)]
        self.thm_features = [f'thm_{i}' for i in range(1, 6)]
        self.features += self.thm_features

        # thm_*, tof_*特徴量が欠損しているレコードを削除
        target_cols = self.tof_features + self.thm_features
        # グルーピングして全欠損判定
        missing_sequence_ids = (
            df.groupby('sequence_id')[target_cols]
            .apply(lambda g: g.isna().all().all())  # グループ内の全セル欠損？
            .loc[lambda s: s]                      # True のものだけ残す
            .index
            .tolist()
        )
        sequence_ids = [x for x in sequence_ids if x not in missing_sequence_ids]
        self.length = len(sequence_ids)

        dfs = []
        for sequence_id in tqdm(sequence_ids):
            tmp_df = feature_engineering(df.loc[df['sequence_id']==sequence_id].reset_index(drop=True))
            dfs.append(tmp_df.copy())
        # DataFrameを1個にまとめる
        self.df = pd.concat(dfs, ignore_index=True)

        # tof_*が-1の値をNaNに変換
        self.df.loc[:, self.tof_features] = self.df.loc[:, self.tof_features].mask(self.df[self.tof_features] < 0, np.nan)

        self.all_tof_features = []
        for tof_id in range(1, 6):
            tof_blocks_features = []
            for width in config['tof_blocks']:
                tof_blocks_features += make_blocks(board_size=8, width=width, tof_id=tof_id)
            for idx, tof_block_features in enumerate(tof_blocks_features):
                self.all_tof_features += tof_feature_engineering(self.df, tof_id, idx, config, tof_block_features)
        self.features += self.all_tof_features

        # 標準化
        min_max_features = ['rot_x', 'rot_y', 'rot_z', 'rot_w', 'rot_angle', 'rot_angle_vel', 'angular_distance', 'axis_x', 'axis_y', 'axis_z', 'roll_rad', 'pitch_rad', 'yaw_rad', 'axis_x_vel', 'axis_y_vel', 'axis_z_vel', 'roll_rad_vel', 'pitch_rad_vel', 'yaw_rad_vel']
        std_features = [x for x in self.features if x not in min_max_features]
        min_max_norm(self.df)
        self.feature_scaler = StandardScaler()
        self.feature_scaler.fit(self.df[std_features])
        self.df[std_features] = self.feature_scaler.transform(self.df[std_features])

        # 欠損値補完
        self.df[self.features] = self.df.groupby('sequence_id')[self.features].ffill().bfill().fillna(0)

        # index -> idxes
        self.seq_idxes = dict()
        for i, sequence_id in enumerate(sequence_ids):
            self.seq_idxes[i] = np.flatnonzero(self.df['sequence_id'] == sequence_id)
        
    def __len__(self):
        return self.length
    
    def get_scaler(self):
        return self.feature_scaler
    
    def create_sequence(self, idx):
        # 該当シーケンスを取り出す
        df = self.df.iloc[self.seq_idxes[idx]].reset_index(drop=True)
        data, label = df[self.features].to_numpy(), self.gestures_to_classes[df.iloc[0]['gesture']]

        # データ拡張
        n_rows = data.shape[0]
        if n_rows >= self.sequence_size:
            # ランダムクロップ
            if self.config['random_crop']['use'] and self.config['random_crop']['p'] >= random.uniform(0.0, 1.0):
                start = random.randint(0, n_rows - self.sequence_size)
                data = data[start:start + self.sequence_size]
            else:
                data = data[-self.sequence_size:]
        else:
            padding = np.zeros((self.sequence_size-n_rows, len(self.features)), dtype=np.float32)
            data = np.vstack([data, padding])

        # 振幅スケーリング
        if self.config['amp_scale']['use'] and self.config['amp_scale']['p'] >= random.uniform(0.0, 1.0):
            data *= random.uniform(0.9, 1.1)

        # gaussian Noise付与
        if self.config['gaussian_noise']['use'] and self.config['gaussian_noise']['p'] >= random.uniform(0.0, 1.0):
            data = data + np.random.normal(0, self.config['gaussian_noise']['sigma'], size=data.shape)

        return data, label

    def __getitem__(self, idx):
        # 該当シーケンスを取り出す
        data, label = self.create_sequence(idx)

        # One-Hotラベルの作成
        labels = [1/len(self.gestures_to_classes)] * len(self.gestures_to_classes)
        labels[label] += 0.9

        # MixUpの使用
        if self.config['mixup']['use'] and self.config['mixup']['p'] >= random.uniform(0.0, 1.0):
            while True:
                tmp_idx = random.randint(0, self.length - 1)
                if tmp_idx != idx:
                    break
            lam = np.random.beta(self.config['mixup']['alpha'], self.config['mixup']['alpha'])
            tmp_data, tmp_label = self.create_sequence(tmp_idx)

            data = lam * data + (1 - lam) * tmp_data
            labels[label] = lam * 0.9 + 1/len(self.gestures_to_classes)
            labels[tmp_label] = (1 - lam) * 0.9+ 1/len(self.gestures_to_classes)

        return torch.tensor(data, dtype=torch.float32), torch.tensor(labels, dtype=torch.float32)
    
class Val_Dataset(Dataset):
    def __init__(self, df, sequence_ids, gestures_to_classes, config, feature_scaler):
        self.sequence_ids = sequence_ids
        self.features = copy.deepcopy(config['imu_features'])
        self.imu_features = copy.deepcopy(config['imu_features'])
        self.sequence_size = config['model']['sequence_size']
        self.gestures_to_classes = gestures_to_classes
        self.config = config
        self.tof_blocks = config['tof_blocks']

        self.tof_features = [f'tof_{i}_v{j}' for i in range(1, 6) for j in range(64)]
        self.thm_features = [f'thm_{i}' for i in range(1, 6)]
        self.features += self.thm_features

        # tof_*が-1の値をNaNに変換
        df.loc[:, self.tof_features] = df.loc[:, self.tof_features].mask(df[self.tof_features] < 0, np.nan)

        # thm_*, tof_*特徴量が欠損しているレコードを削除
        target_cols = self.tof_features + self.thm_features
        # グルーピングして全欠損判定
        missing_sequence_ids = (
            df.groupby('sequence_id')[target_cols]
            .apply(lambda g: g.isna().all().all())  # グループ内の全セル欠損？
            .loc[lambda s: s]                      # True のものだけ残す
            .index
            .tolist()
        )
        sequence_ids = [x for x in sequence_ids if x not in missing_sequence_ids]
        self.length = len(sequence_ids)

        dfs = []
        for sequence_id in tqdm(sequence_ids):
            tmp_df = feature_engineering(df.loc[df['sequence_id']==sequence_id].reset_index(drop=True))
            # リストに追加
            dfs.append(tmp_df.copy())
        # DataFrameを1個にまとめる
        self.df = pd.concat(dfs, ignore_index=True)

        # tof_*が-1の値をNaNに変換
        self.df.loc[:, self.tof_features] = self.df.loc[:, self.tof_features].mask(self.df[self.tof_features] < 0, np.nan)

        self.all_tof_features = []
        for tof_id in range(1, 6):
            tof_blocks_features = []
            for width in config['tof_blocks']:
                tof_blocks_features += make_blocks(board_size=8, width=width, tof_id=tof_id)
            for idx, tof_block_features in enumerate(tof_blocks_features):
                self.all_tof_features += tof_feature_engineering(self.df, tof_id, idx, config, tof_block_features)
        self.features += self.all_tof_features

        # 標準化
        min_max_features = ['rot_x', 'rot_y', 'rot_z', 'rot_w', 'rot_angle', 'rot_angle_vel', 'angular_distance', 'axis_x', 'axis_y', 'axis_z', 'roll_rad', 'pitch_rad', 'yaw_rad', 'axis_x_vel', 'axis_y_vel', 'axis_z_vel', 'roll_rad_vel', 'pitch_rad_vel', 'yaw_rad_vel']
        std_features = [x for x in self.features if x not in min_max_features]
        min_max_norm(self.df)
        self.df[std_features] = feature_scaler.transform(self.df[std_features])
        # 欠損値補完
        self.df[self.features] = self.df.groupby('sequence_id')[self.features].ffill().bfill().fillna(0)

        # index -> idxes
        self.seq_idxes = dict()
        for i, sequence_id in enumerate(sequence_ids):
            self.seq_idxes[i] = np.flatnonzero(self.df['sequence_id'] == sequence_id)
        
    def __len__(self):
        return self.length
    
    def create_sequence(self, idx):
        # 該当シーケンスを取り出す
        df = self.df.iloc[self.seq_idxes[idx]].reset_index(drop=True)
        data, label = df[self.features].to_numpy(), self.gestures_to_classes[df.iloc[0]['gesture']]

        n_rows = data.shape[0]
        if n_rows >= self.sequence_size:
            data = data[-self.sequence_size:]
        else:
            padding = np.zeros((self.sequence_size-n_rows, len(self.features)), dtype=np.float32)
            data = np.vstack([data, padding])

        return data, label
    
    def __getitem__(self, idx):
        # 該当するシーケンスを取り出す
        data, label = self.create_sequence(idx)

        return torch.tensor(data, dtype=torch.float32), torch.tensor(label, dtype=torch.long)