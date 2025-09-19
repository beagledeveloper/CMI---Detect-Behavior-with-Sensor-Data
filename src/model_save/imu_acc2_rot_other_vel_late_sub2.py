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

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.optim import AdamW

from timm.scheduler import CosineLRScheduler
from transformers import get_cosine_schedule_with_warmup

from dataset.imu_dataset_acc2_rot_other_resnet_late_fillNA import Train_Dataset, Val_Dataset
from labels.gesture import gestures_to_classes, classes_to_gestures
from models import imu_acc2_rot_other_vel_resnet
from metric.score import score

def seed_torch(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

def factory_model(config):
    if config['model_name'] == 'ResNetClassifier1':
        return imu_acc2_rot_other_vel_resnet.ResNetClassifier1(config)
    elif config['model_name'] == 'ResNetClassifier2':
        return imu_acc2_rot_other_vel_resnet.ResNetClassifier2(config)
    elif config['model_name'] == 'SeResNetClassifier1':
        return imu_acc2_rot_other_vel_resnet.SeResNetClassifier1(config)
    elif config['model_name'] == 'SeResNetClassifier2':
        return imu_acc2_rot_other_vel_resnet.SeResNetClassifier2(config)
    if config['model_name'] == 'ResNetClassifier3':
        return imu_acc2_rot_other_vel_resnet.ResNetClassifier3(config)
    elif config['model_name'] == 'ResNetClassifier4':
        return imu_acc2_rot_other_vel_resnet.ResNetClassifier4(config)
    elif config['model_name'] == 'SeResNetClassifier3':
        return imu_acc2_rot_other_vel_resnet.SeResNetClassifier3(config)
    elif config['model_name'] == 'SeResNetClassifier4':
        return imu_acc2_rot_other_vel_resnet.SeResNetClassifier4(config)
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

    # ここで「mask かつ rot_w < 0」の行だけ符号反転
    sub = mask & (df['rot_w'] < 0)
    df.loc[sub, ['rot_x', 'rot_y', 'rot_z', 'rot_w']] *= -1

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
    print(tof_names)
    print(len(df.loc[m, tof_names]))
    print(tof.shape, flush=True)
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

    df = z_axis_rotation(df)
    df = left2right(df)
    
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

    # 入力特徴は使わなくても OK（split の第 1 引数用にダミーを渡す）
    X_dummy = pd.DataFrame(index=df_unique.index)
    # 交差検証の定義
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    # 損失関数の定義
    loss_fn = nn.CrossEntropyLoss()

    # 交差検証
    for fold, (train_idx, val_idx) in enumerate(cv.split(X_dummy, y, groups), start=1):
        # sequence idを取得
        train_seq_ids, val_seq_ids = df_unique.iloc[train_idx]['sequence_id'].values, df_unique.iloc[val_idx]['sequence_id'].values
        # Datasetインスタンス生成
        train_dataset = Train_Dataset(df, train_seq_ids, gestures_to_classes, config)
        feature_scaler = train_dataset.get_scaler()
        # Scalerを保存
        joblib.dump(feature_scaler, os.path.join(output_dir, f"scaler_{fold}.pkl"))
        val_dataset = Val_Dataset(df, val_seq_ids, gestures_to_classes, config, feature_scaler=feature_scaler)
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
            train_losses = []
            for inputs, labels in tqdm(train_dataloader):
                inputs = inputs.to('cuda')
                labels = labels.to('cuda')
                optimizer.zero_grad()

                outputs = model(inputs)
                loss = loss_fn(outputs, labels)
                train_losses.append(loss.item())
                
                # スケールした勾配を作る
                loss.backward()
                optimizer.step()

            scheduler.step()
            if epoch == config['save_epoch']:
                # 学習済みモデルを保存
                torch.save(model.state_dict(), os.path.join(output_dir, f"model_{fold}.pth"))
            
            # 検証ループ
            model.eval()
            submission_records = []
            solution_records = []
            record_id = 0
            for inputs, labels in val_dataloader:
                inputs = inputs.to('cuda')

                with torch.no_grad():
                    outputs = model(inputs)

                for output, label in zip(outputs, labels):
                    pred_label = int(torch.argmax(output).to('cpu'))
                    submission_records.append({'id': record_id, 'gesture': classes_to_gestures[pred_label]})
                    solution_records.append({'id': record_id, 'gesture': classes_to_gestures[int(label)]})
                    record_id += 1
            submission_df = pd.DataFrame(submission_records)
            solution_df = pd.DataFrame(solution_records) 
            metric_score = score(solution_df, submission_df, "id")

            if epoch not in scores:
                scores[epoch] = []
            scores[epoch].append(metric_score)
            
            print(f"fold:{fold}/5, epoch:{epoch+1}/{config['epoch']}")
            print(f"Train Loss: {np.mean(train_losses)}")
            print(f"Val Score: {metric_score}")
            print()

    opt_epoch, opt_value = 0, 0
    for key, value in scores.items():
        print(f"{key}: scores {value}, mean_score {np.mean(value)}")
        if opt_value < np.mean(value):
            opt_epoch, opt_value = key, np.mean(value)
    print(f"Optimal Epoch: {opt_epoch}, Scores: {opt_value}")

            
