# -*- coding: utf-8 -*-
"""
SleepModelの構造を可視化するスクリプト

可視化内容:
1) torchinfo によるレイヤーサマリ (入出力サイズ/パラメータ数)
2) torchviz(Graphviz) による計算グラフPNG保存
3) matplotlib による独自のアーキテクチャ図

出力:
  - sleep_model_graph.png (計算グラフ)
  - sleep_model_architecture.png (アーキテクチャ図)
  - sleep_model_summary.txt (モデルサマリ)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy
import os
import sys

# vis_model.pyからモデルクラスをインポート
sys.path.append('/home/kzkknmt/kaggle/CMI3/cmi-detect-behavior-with-sensor-data/src/models')
from vis_model import SleepModel, SEScale, ResidualGRU

# 可視化ライブラリ
try:
    from torchinfo import summary
    TORCHINFO_AVAILABLE = True
except ImportError:
    print("torchinfo not available. Install with: pip install torchinfo")
    TORCHINFO_AVAILABLE = False

try:
    from torchviz import make_dot
    TORCHVIZ_AVAILABLE = True
except ImportError:
    print("torchviz not available. Install with: pip install torchviz")
    TORCHVIZ_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    print("matplotlib not available. Install with: pip install matplotlib")
    MATPLOTLIB_AVAILABLE = False


def create_model_summary(model, input_size, filename="sleep_model_summary.txt"):
    """モデルサマリをテキストファイルに保存"""
    if not TORCHINFO_AVAILABLE:
        print("torchinfo is not available. Skipping summary.")
        return
    
    with open(filename, 'w', encoding='utf-8') as f:
        # リダイレクトしてファイルに書き込み
        import sys
        original_stdout = sys.stdout
        sys.stdout = f
        
        print("=" * 80)
        print("SleepModel Architecture Summary")
        print("=" * 80)
        print()
        
        # モデルサマリを出力
        summary(model, input_size=input_size, verbose=2)
        
        print("\n" + "=" * 80)
        print("Model Components Detail")
        print("=" * 80)
        
        # 各コンポーネントの詳細
        print("\n1. SEScale Components:")
        for name, module in model.named_modules():
            if isinstance(module, SEScale):
                print(f"  - {name}: input_dim={module.fc1.in_features}, reduction_ratio={module.fc1.in_features//module.fc1.out_features}")
        
        print("\n2. ResidualGRU Layers:")
        for i, gru_layer in enumerate(model.gru_layers):
            print(f"  - Layer {i}: hidden_size={gru_layer.hidden_size}, bidirectional={gru_layer.gru.bidirectional}")
        
        print("\n3. Convolutional Layers:")
        conv_layers = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv1d):
                conv_layers.append((name, module))
        
        for name, conv in conv_layers:
            print(f"  - {name}: in_channels={conv.in_channels}, out_channels={conv.out_channels}, "
                  f"kernel_size={conv.kernel_size[0]}, stride={conv.stride[0]}, padding={conv.padding}")
        
        sys.stdout = original_stdout
    
    print(f"Model summary saved to {filename}")


def create_computation_graph(model, input_tensor, filename="sleep_model_graph"):
    """計算グラフを生成してPNGで保存"""
    if not TORCHVIZ_AVAILABLE:
        print("torchviz is not available. Skipping computation graph.")
        return
    
    model.eval()
    output = model(input_tensor)
    
    # 計算グラフを作成
    dot = make_dot(output, params=dict(model.named_parameters()))
    dot.render(filename, format='png', cleanup=True)
    print(f"Computation graph saved to {filename}.png")


def create_architecture_diagram(model, filename="sleep_model_architecture.png"):
    """独自のアーキテクチャ図を作成"""
    if not MATPLOTLIB_AVAILABLE:
        print("matplotlib is not available. Skipping architecture diagram.")
        return
    
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis('off')
    
    # 色定義
    colors = {
        'input': '#E3F2FD',
        'linear': '#BBDEFB',
        'conv': '#90CAF9',
        'gru': '#64B5F6',
        'output': '#42A5F5',
        'attention': '#FFF3E0'
    }
    
    # タイトル
    ax.text(5, 11.5, 'SleepModel Architecture', fontsize=16, fontweight='bold', ha='center')
    
    # 入力層
    input_rect = patches.Rectangle((1, 10), 8, 0.8, linewidth=1, edgecolor='black', 
                                  facecolor=colors['input'])
    ax.add_patch(input_rect)
    ax.text(5, 10.4, f'Input: numerical_input_size → {model.hidden_size}', ha='center', fontsize=10)
    
    # Numerical Linear + SEScale
    linear1_rect = patches.Rectangle((1, 9), 8, 0.8, linewidth=1, edgecolor='black', 
                                    facecolor=colors['attention'])
    ax.add_patch(linear1_rect)
    ax.text(5, 9.4, 'SEScale + Linear + Dropout + PReLU', ha='center', fontsize=10)
    
    # Input Linear + SEScale
    linear2_rect = patches.Rectangle((1, 8), 8, 0.8, linewidth=1, edgecolor='black', 
                                    facecolor=colors['attention'])
    ax.add_patch(linear2_rect)
    ax.text(5, 8.4, 'SEScale + Linear + Dropout + PReLU', ha='center', fontsize=10)
    
    # Convolutional Layers
    conv_rect = patches.Rectangle((1, 6.5), 8, 1.2, linewidth=1, edgecolor='black', 
                                 facecolor=colors['conv'])
    ax.add_patch(conv_rect)
    ax.text(5, 7.3, f'1D Convolutions', ha='center', fontsize=11, fontweight='bold')
    ax.text(5, 7.0, f'Initial: kernel=5, stride=1', ha='center', fontsize=9)
    ax.text(5, 6.8, f'Multi-scale: kernels={model.kernel_sizes}, stride={model.stride}', ha='center', fontsize=9)
    
    # GRU Layers
    gru_rect = patches.Rectangle((1, 4.5), 8, 1.5, linewidth=1, edgecolor='black', 
                                facecolor=colors['gru'])
    ax.add_patch(gru_rect)
    ax.text(5, 5.5, f'Residual GRU Layers (×{model.n_layers})', ha='center', fontsize=11, fontweight='bold')
    ax.text(5, 5.2, f'Bidirectional GRU + Residual Connection', ha='center', fontsize=9)
    ax.text(5, 4.9, f'Hidden Size: {model.hidden_size}', ha='center', fontsize=9)
    ax.text(5, 4.7, f'Each layer: GRU → Linear → LayerNorm → PReLU + Residual', ha='center', fontsize=8)
    
    # Output Layer
    output_rect = patches.Rectangle((1, 3), 8, 1.2, linewidth=1, edgecolor='black', 
                                   facecolor=colors['output'])
    ax.add_patch(output_rect)
    ax.text(5, 3.8, 'Output Layer', ha='center', fontsize=11, fontweight='bold')
    ax.text(5, 3.5, f'{model.hidden_size} → 32 → 18 classes', ha='center', fontsize=9)
    ax.text(5, 3.2, 'Linear + BatchNorm1d + Dropout + ReLU + Linear', ha='center', fontsize=8)
    
    # パラメータ情報
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    ax.text(5, 2.2, f'Total Parameters: {total_params:,}', ha='center', fontsize=10, fontweight='bold')
    ax.text(5, 1.9, f'Trainable Parameters: {trainable_params:,}', ha='center', fontsize=10)
    
    # 矢印を描画
    arrow_props = dict(arrowstyle='->', lw=2, color='black')
    positions = [10, 9, 8, 6.5, 4.5, 3]
    for i in range(len(positions)-1):
        ax.annotate('', xy=(5, positions[i+1]+0.8), xytext=(5, positions[i]),
                   arrowprops=arrow_props)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Architecture diagram saved to {filename}")


def main():
    """メイン実行関数"""
    print("SleepModel可視化を開始します...")
    
    # モデル作成（数値入力サイズは例として72を使用）
    numerical_input_size = 72  # acc(3) + rot(4) + thm(5) + tof(60) = 72
    model = SleepModel(numerical_input_size=numerical_input_size).to('cuda')
    
    # ダミー入力データ作成 (batch_size=2, sequence_length=100, features=72)
    batch_size = 2
    sequence_length = 128
    input_tensor = torch.randn(batch_size, sequence_length, numerical_input_size).to('cuda')


    print(input_tensor.device)


    print(f"モデル作成完了: 入力サイズ {input_tensor.shape}")
    
    # 1. モデルサマリ作成
    print("\n1. モデルサマリを作成中...")
    create_model_summary(model, input_size=(sequence_length, numerical_input_size))
    
    # 2. 計算グラフ作成
    print("\n2. 計算グラフを作成中...")
    create_computation_graph(model, input_tensor)
    
    # 3. アーキテクチャ図作成
    print("\n3. アーキテクチャ図を作成中...")
    create_architecture_diagram(model)
    
    print("\n" + "="*50)
    print("可視化完了!")
    print("生成されたファイル:")
    if os.path.exists("sleep_model_summary.txt"):
        print("  - sleep_model_summary.txt (モデル詳細サマリ)")
    if os.path.exists("sleep_model_graph.png"):
        print("  - sleep_model_graph.png (PyTorch計算グラフ)")
    if os.path.exists("sleep_model_architecture.png"):
        print("  - sleep_model_architecture.png (アーキテクチャ図)")
    print("="*50)


if __name__ == "__main__":
    main()