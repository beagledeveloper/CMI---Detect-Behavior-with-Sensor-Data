import sys, os
import random
sys.path.append('..')
import argparse
import yaml

from tqdm import tqdm

import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedGroupKFold

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.optim import AdamW

from timm.scheduler import CosineLRScheduler
from transformers import get_cosine_schedule_with_warmup

from dataset.imu_dataset_fast import Train_Dataset, Val_Dataset
from labels.gesture import gestures_to_classes, classes_to_gestures
from models import base_model2, ResNet, SEResNet
from metric.score import score

def seed_torch(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

def factory_model(config):
    if config['model_name'] == 'SleepModel':
        return base_model2.SleepModel(config)
    elif config['model_name'] == 'ResNet1DClassifier':
        return ResNet.ResNet1DClassifier(config)
    elif config['model_name'] == 'ResNet1DGRUClassifier':
        return ResNet.ResNet1DGRUClassifier(config)
    elif config['model_name'] == 'ResNet1DLSTMClassifier':
        return ResNet.ResNet1DLSTMClassifier(config)
    elif config['model_name'] == 'SeResNet1DClassifier':
        return ResNet.SeResNet1DClassifier(config)
    elif config['model_name'] == 'SeResNet1DGRUClassifier':
        return ResNet.SeResNet1DGRUClassifier(config)
    elif config['model_name'] == 'SeResNet1DLSTMClassifier':
        return ResNet.SeResNet1DLSTMClassifier(config)
    elif config['model_name'] == 'SEResNetResNet1DClassifier':
        return SEResNet.ResNet1DClassifier(config)
    else:
        raise ValueError('Model Name Key Error.')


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

    # Seed固定
    seed_torch()

    # 学習データ読み込み
    df = pd.read_csv('train.csv')
    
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
        train_dataset, val_dataset = Train_Dataset(df, train_seq_ids, gestures_to_classes, config), Val_Dataset(df, val_seq_ids, gestures_to_classes, config)
        # DataLoaderインスタンス生成
        train_dataloader, val_dataloader = DataLoader(dataset=train_dataset, batch_size=config['train_batch'], shuffle=True, num_workers=2, pin_memory=True), DataLoader(dataset=val_dataset, batch_size=config['val_batch'], shuffle=False)

        # model生成
        model = factory_model(config)
        model.to('cuda')
        optimizer = AdamW(model.parameters(), lr=config['lr'])
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=config['num_warmup_steps'], num_training_steps=config['epoch'], num_cycles=0.5)

        scaler = GradScaler(init_scale=4096)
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

                with autocast(device_type="cuda"):
                    outputs = model(inputs)
                    loss = loss_fn(outputs, labels)
                    train_losses.append(loss.item())
                
                # スケールした勾配を作る
                scaler.scale(loss).backward()
                # optimizerに割り当てられた勾配をアンスケールしてパラメータの更新
                # ★ここが重要：スケールを元に戻す（各 param.grad が実値になる）
                scaler.unscale_(optimizer)

                # 勾配クリップ（L2ノルム）
                total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()

            scheduler.step()
            
            # 検証ループ
            model.eval()
            submission_records = []
            solution_records = []
            record_id = 0
            for inputs, labels in val_dataloader:
                inputs = inputs.to('cuda')
                with autocast(device_type="cuda"):
                    with torch.no_grad():
                        outputs = model(inputs)

                for output, label in zip(outputs, labels):
                    pred_label = int(torch.argmax(output).to('cpu'))
                    submission_records.append({'id': record_id, 'gesture': classes_to_gestures[pred_label]})
                    solution_records.append({'id': record_id, 'gesture': classes_to_gestures[int(label)]})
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

            
