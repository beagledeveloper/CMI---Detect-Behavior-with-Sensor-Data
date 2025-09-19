import sys, os
import random
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import argparse
import yaml
import joblib

from tqdm import tqdm

import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.optim import AdamW

from timm.scheduler import CosineLRScheduler
from transformers import get_cosine_schedule_with_warmup

from dataset.imu_z_rot_det import Train_Dataset, Val_Dataset, CombinedDataset, TrainReverse_Dataset
from labels.gesture import gestures_to_classes, classes_to_gestures
from models import imu_z_rot_det

def seed_torch(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

def factory_model(config):
    if config['model_name'] == 'ResNetClassifier1':
        return imu_z_rot_det.ResNetClassifier1(config)
    elif config['model_name'] == 'ResNetClassifier2':
        return imu_z_rot_det.ResNetClassifier2(config)
    elif config['model_name'] == 'SeResNetClassifier1':
        return imu_z_rot_det.SeResNetClassifier1(config)
    elif config['model_name'] == 'SeResNetClassifier2':
        return imu_z_rot_det.SeResNetClassifier2(config)
    if config['model_name'] == 'ResNetClassifier3':
        return imu_z_rot_det.ResNetClassifier3(config)
    elif config['model_name'] == 'ResNetClassifier4':
        return imu_z_rot_det.ResNetClassifier4(config)
    elif config['model_name'] == 'SeResNetClassifier3':
        return imu_z_rot_det.SeResNetClassifier3(config)
    elif config['model_name'] == 'SeResNetClassifier4':
        return imu_z_rot_det.SeResNetClassifier4(config)
    elif config['model_name'] == 'SeResNetClassifier5':
        return imu_z_rot_det.SeResNetClassifier5(config)
    else:
        raise ValueError('Model Name Key Error.')

def z_axis_rotation(df):
    mask = df['subject'].isin(['SUBJ_019262', 'SUBJ_045235'])

    # acc / rot
    df.loc[mask, ['acc_x', 'acc_y']] *= -1
    w = df.loc[mask, 'rot_w'].copy()
    x = df.loc[mask, 'rot_x'].copy()
    y = df.loc[mask, 'rot_y'].copy()
    z = df.loc[mask, 'rot_z'].copy()
    df.loc[mask, 'rot_w'] = -z.values
    df.loc[mask, 'rot_x'] =  y.values
    df.loc[mask, 'rot_y'] = -x.values
    df.loc[mask, 'rot_z'] =  w.values

    # thm  ← 列全体に代入しないよう必ず mask を付ける
    thm_2 = df.loc[mask, 'thm_2'].copy()
    thm_3 = df.loc[mask, 'thm_3'].copy()
    thm_4 = df.loc[mask, 'thm_4'].copy()
    thm_5 = df.loc[mask, 'thm_5'].copy()
    df.loc[mask, 'thm_2'] = thm_4.values
    df.loc[mask, 'thm_4'] = thm_2.values
    df.loc[mask, 'thm_3'] = thm_5.values
    df.loc[mask, 'thm_5'] = thm_3.values

    # tof（元コード通りでOK。最後の代入はすでに mask 付き）
    tof_names = [f'tof_{i}_v{j}' for i in range(1, 6) for j in range(64)]
    tof = df.loc[mask, tof_names].values.copy()
    tof = tof.reshape(-1, 5, 8, 8)
    tof = np.rot90(tof, k=2, axes=(2, 3))
    tof = tof[:, [0, 3, 4, 1, 2]]
    tof = tof.reshape(-1, 5*8*8)
    df.loc[mask, tof_names] = tof

    return df

def z_axis_rotation_reverse(df):
    mask = ~df['subject'].isin(['SUBJ_019262', 'SUBJ_045235'])

    # acc / rot
    df.loc[mask, ['acc_x', 'acc_y']] *= -1
    w = df.loc[mask, 'rot_w'].copy()
    x = df.loc[mask, 'rot_x'].copy()
    y = df.loc[mask, 'rot_y'].copy()
    z = df.loc[mask, 'rot_z'].copy()
    df.loc[mask, 'rot_w'] = -z.values
    df.loc[mask, 'rot_x'] =  y.values
    df.loc[mask, 'rot_y'] = -x.values
    df.loc[mask, 'rot_z'] =  w.values

    # thm  ← 列全体に代入しないよう必ず mask を付ける
    thm_2 = df.loc[mask, 'thm_2'].copy()
    thm_3 = df.loc[mask, 'thm_3'].copy()
    thm_4 = df.loc[mask, 'thm_4'].copy()
    thm_5 = df.loc[mask, 'thm_5'].copy()
    df.loc[mask, 'thm_2'] = thm_4.values
    df.loc[mask, 'thm_4'] = thm_2.values
    df.loc[mask, 'thm_3'] = thm_5.values
    df.loc[mask, 'thm_5'] = thm_3.values

    # tof（元コード通りでOK。最後の代入はすでに mask 付き）
    tof_names = [f'tof_{i}_v{j}' for i in range(1, 6) for j in range(64)]
    tof = df.loc[mask, tof_names].values.copy()
    tof = tof.reshape(-1, 5, 8, 8)
    tof = np.rot90(tof, k=2, axes=(2, 3))
    tof = tof[:, [0, 3, 4, 1, 2]]
    tof = tof.reshape(-1, 5*8*8)
    df.loc[mask, tof_names] = tof

    return df


def left2right(df):
    demo_df = pd.read_csv('train_demographics.csv')
    df = df.merge(demo_df, on="subject", how="left")  # 新しいDFになるので戻り値で返す

    # IMU
    df.loc[df['handedness']==0, 'acc_x'] *= -1.0
    df.loc[df['handedness']==0, 'rot_y'] *= -1.0
    df.loc[df['handedness']==0, 'rot_z'] *= -1.0

    # thm（ここも mask を保ったまま swap）
    m = df['handedness']==0
    thm_3 = df.loc[m, 'thm_3'].copy()
    thm_5 = df.loc[m, 'thm_5'].copy()
    df.loc[m, 'thm_5'] = thm_3.values
    df.loc[m, 'thm_3'] = thm_5.values

    # tof
    tof_names = [f'tof_{i}_v{j}' for i in range(1, 6) for j in range(64)]
    tof = df.loc[m, tof_names].values.copy()
    tof = tof.reshape(-1, 5, 8, 8)

    tof = tof[:, [0, 1, 4, 3, 2]]
    tof = np.flip(tof, 3)
    tof = tof.reshape(-1, 5*8*8)
    df.loc[m, tof_names] = tof

    return df

def get_ouput_dir():
    # 実行しているスクリプトのフルパス
    script_path = sys.argv[0]
    # ファイル名のみ（拡張子つき）
    script_name_with_ext = os.path.basename(script_path)
    # 拡張子を外す
    script_name = os.path.splitext(script_name_with_ext)[0]

    # 実行しているスクリプトのフルパス
    config_path = sys.argv[1]
    # ファイル名のみ（拡張子つき）
    config_name_with_ext = os.path.basename(config_path)
    # 拡張子を外す
    config_name = os.path.splitext(config_name_with_ext)[0]

    return os.path.join('models',f'{script_name}',f'{config_name}')

if __name__ == '__main__':
    # 引数の定義
    parser = argparse.ArgumentParser(description="YAMLファイルを読み込むスクリプト")
    parser.add_argument("yaml_file", help="読み込むYAMLファイルのパス")
    args = parser.parse_args()

    # YAMLファイルの読み込み
    try:
        with open(args.yaml_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        print(config)
    except FileNotFoundError:
        print(f"ファイルが見つかりません: {args.yaml_file}")
    except yaml.YAMLError as e:
        print(f"YAMLの読み込み中にエラーが発生しました:\n{e}")
    
    # モデルの出力先ディレクトリパスを取得
    output_dir = get_ouput_dir()
    os.makedirs(output_dir, exist_ok=True)

    # Seed固定
    seed_torch()

    # 学習データ読み込み
    df = pd.read_csv('train.csv')

    # 正位置データ
    normal_df = z_axis_rotation(df.copy())
    normal_df = left2right(normal_df)
    normal_df['z_orientation'] = 0
    # 逆位置データ
    reverse_df = z_axis_rotation_reverse(df.copy())
    reverse_df = left2right(reverse_df)
    reverse_df['z_orientation'] = 1
    
    # 例: df は元の DataFrame、sequence_id がキー列
    df_unique = (
        df                 # 元の DataFrame
        .drop_duplicates(
            subset='sequence_id',  # 重複判定に使う列
            keep='first'           # 'first' → 最初の行を残す（'last' なら最後）
        )
        .reset_index(drop=True)    # 行番号を振り直す（任意）
    ).reset_index(drop=True)

    y       = df_unique["gesture"]          # ← クラス（カテゴリ変数）
    groups  = df_unique["subject"]          # ← グループ（同じ subject は同一 Fold）

    scores = dict()
    all_results = dict()

    # 入力特徴は使わなくても OK（split の第 1 引数用にダミーを渡す）
    X_dummy = pd.DataFrame(index=df_unique.index)
    # 交差検証の定義
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    # 損失関数の定義
    loss_fn = nn.BCEWithLogitsLoss()

    # 交差検証
    for fold, (train_idx, val_idx) in enumerate(cv.split(X_dummy, y, groups), start=1):
        # sequence idを取得
        train_seq_ids, val_seq_ids = df_unique.iloc[train_idx]['sequence_id'].values, df_unique.iloc[val_idx]['sequence_id'].values
        # Datasetインスタンス生成
        normal_train_dataset = Train_Dataset(normal_df, train_seq_ids, config)
        feature_scaler = normal_train_dataset.get_scaler()
        # Scalerを保存
        joblib.dump(feature_scaler, os.path.join(output_dir, f"scaler_{fold}.pkl"))
        reverse_train_dataset = TrainReverse_Dataset(reverse_df, train_seq_ids, config, feature_scaler)
        normal_val_dataset, reverse_val_dataset = Val_Dataset(normal_df, val_seq_ids, config, feature_scaler=feature_scaler), Val_Dataset(reverse_df, val_seq_ids, config, feature_scaler=feature_scaler)
        train_dataset = CombinedDataset(normal_train_dataset, reverse_train_dataset)
        val_dataset = CombinedDataset(normal_val_dataset, reverse_val_dataset)
        # DataLoaderインスタンス生成
        train_dataloader, val_dataloader = DataLoader(dataset=train_dataset, batch_size=config['train_batch'], shuffle=True, num_workers=2, pin_memory=True), DataLoader(dataset=val_dataset, batch_size=config['val_batch'], shuffle=False)

        # model生成
        model = factory_model(config)
        model.to('cuda')
        optimizer = AdamW(model.parameters(), lr=config['lr'])
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=config['num_warmup_steps'], num_training_steps=config['epoch'], num_cycles=0.5)

        for epoch in tqdm(range(config['epoch'])):
            # ---- 学習率を取得 ----
            current_lrs = scheduler.get_last_lr()          # 1.4 以降
            # current_lrs = optimizer.param_groups[0]['lr'] # 汎用・単一グループならこれで十分

            print(f"Epoch {epoch:02d} | LR = {current_lrs}")
            # 学習ループ
            model.train()
            train_losses = 0
            for inputs, labels in tqdm(train_dataloader):
                inputs = inputs.to('cuda')
                labels = labels.to('cuda').float().unsqueeze(1)
                optimizer.zero_grad()

                outputs = model(inputs)
                loss = loss_fn(outputs, labels)
                train_losses += loss.item()
                
                # スケールした勾配を作る
                loss.backward()
                optimizer.step()

            scheduler.step()
            if epoch == config['save_epoch']:
                # 学習済みモデルを保存
                torch.save(model.state_dict(), os.path.join(output_dir, f"model_{fold}.pth"))
            
            # 検証ループ
            model.eval()
            val_losses = 0
            preds, gt = list(), list()
            for inputs, labels in val_dataloader:
                inputs = inputs.to('cuda')
                labels = labels.to('cuda').float().unsqueeze(1)

                with torch.no_grad():
                    outputs = model(inputs)
                    loss = loss_fn(outputs, labels)
                    val_losses += loss.item()
                
                preds.append(torch.sigmoid(outputs).detach().squeeze(1).to('cpu').numpy())
                gt.append(labels.squeeze(1).to('cpu').numpy())
            preds, gt = np.hstack(preds), np.hstack(gt)
            max_f1 = 0
            opt_result = tuple
            for th in range(1, 10):
                precision, recall, f1 = precision_score(gt>0.5, preds > (th/10)), recall_score(gt>0.5, preds > (th/10)), f1_score(gt>0.5, preds > (th/10))
                if f1 > max_f1:
                    max_f1 = f1
                    opt_result = (recall, precision, f1, th/10)
            if epoch not in scores:
                scores[epoch] = []
                all_results[epoch] = []
            scores[epoch].append(opt_result[2])
            all_results[epoch].append(opt_result)
            
            print(f"fold:{fold}/5, epoch:{epoch+1}/{config['epoch']}")
            print(f"Train Loss: {train_losses/len(train_dataloader)}")
            print(f"Val Loss: {val_losses/len(val_dataloader)}")
            print(f"Recall: {opt_result[0]}, Precision: {opt_result[1]}, f1: {opt_result[2]}, threshold: {opt_result[3]}")
            print()

    opt_epoch, opt_value = 0, 0
    for key, value in scores.items():
        print(f"{key}: scores {value}, mean_score {np.mean(value)}")
        print(all_results[key])
        if opt_value < np.mean(value):
            opt_epoch, opt_value = key, np.mean(value)
    print(f"Optimal Epoch: {opt_epoch}, Scores: {opt_value}")
    print(all_results[opt_epoch])

            
