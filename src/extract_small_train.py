import pandas as pd
import os
import sys
sys.path.append("..")

def extract_small_train():
    """
    train.csvから各sequence_idごとにsequence_counterの値が小さい5行と大きい5行を抽出し、
    small_train.csvとして出力する
    """
    # データファイルのパス
    train_path = 'train.csv'
    output_path = 'small_train.csv'
    
    print("train.csvを読み込み中...")
    # train.csvを読み込み
    df = pd.read_csv(train_path)
    
    print(f"元データサイズ: {len(df):,} 行")
    print(f"sequence_idの種類数: {df['sequence_id'].nunique()}")
    
    # 結果を格納するリスト
    selected_rows = []
    
    # 各sequence_idごとに処理
    sequence_ids = df['sequence_id'].unique()
    
    for i, seq_id in enumerate(sequence_ids):
        if (i + 1) % 1000 == 0:
            print(f"処理中: {i+1}/{len(sequence_ids)} sequence_ids完了")
        
        # 該当sequence_idのデータを抽出
        seq_data = df[df['sequence_id'] == seq_id].copy()
        
        # sequence_counterでソート
        seq_data = seq_data.sort_values('sequence_counter')
        
        # 最初の5行と最後の5行を取得
        first_5 = seq_data.head(5)
        last_5 = seq_data.tail(5)
        
        # 重複を避けるため、同じ行が含まれていないかチェック
        # （sequence_counterが少ない場合、重複する可能性がある）
        if len(seq_data) <= 10:
            # 10行以下の場合は全行を選択
            selected_rows.append(seq_data)
        else:
            # 10行を超える場合は最初の5行と最後の5行を選択
            selected_rows.extend([first_5, last_5])
    
    # 結果をまとめる
    print("データを結合中...")
    result_df = pd.concat(selected_rows, ignore_index=True)
    
    # 重複行を削除（念のため）
    result_df = result_df.drop_duplicates()
    
    print(f"抽出後のデータサイズ: {len(result_df):,} 行")
    
    # CSV出力
    print(f"結果を{output_path}に保存中...")
    result_df.to_csv(output_path, index=False)
    
    print("完了!")
    
    # 統計情報を出力
    print(f"\n=== 統計情報 ===")
    print(f"抽出されたsequence_idの数: {result_df['sequence_id'].nunique()}")
    print(f"sequence_counterの範囲:")
    for seq_id in result_df['sequence_id'].unique()[:5]:  # 最初の5つのsequence_idの例
        seq_subset = result_df[result_df['sequence_id'] == seq_id]
        min_counter = seq_subset['sequence_counter'].min()
        max_counter = seq_subset['sequence_counter'].max()
        print(f"  {seq_id}: {min_counter} ~ {max_counter} ({len(seq_subset)}行)")
    print("  ...")

if __name__ == "__main__":
    extract_small_train()