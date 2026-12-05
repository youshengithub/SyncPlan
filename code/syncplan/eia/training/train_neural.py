#!/usr/bin/env python3
"""
EIA 神经网络训练脚本 — EIAMultiAgent 四分类
=============================================
加载 construct_data.py 生成的 neural 模式 .pt 数据，
训练 EIAMultiAgent 模型（Per-Agent 编码 + 求和聚合 + 四分类头）。

支持：
  - CrossEntropyLoss（可配置类别权重）
  - train/val 划分
  - 早停（基于 val loss）
  - 学习率调度（ReduceLROnPlateau）
  - ONNX 导出

用法：
    python train_neural.py --data /path/to/hok_eia_train_data.pt
    python train_neural.py --data /path/to/data.pt --epochs 100 --lr 1e-3
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 添加项目路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from eia.model import EIAMultiAgent


def parse_args():
    parser = argparse.ArgumentParser(description="Train EIAMultiAgent neural network model")
    parser.add_argument("--data", type=str, required=True,
                        help="Path to .pt training data (neural mode)")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Max training epochs (default: 100)")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size (default: 64)")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate (default: 1e-3)")
    parser.add_argument("--weight_decay", type=float, default=1e-4,
                        help="Weight decay (default: 1e-4)")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="Dropout rate (default: 0.1)")
    parser.add_argument("--val_ratio", type=float, default=0.2,
                        help="Validation set ratio (default: 0.2)")
    parser.add_argument("--patience", type=int, default=15,
                        help="Early stopping patience (default: 15)")
    parser.add_argument("--class_weights", type=str, default="auto",
                        help="Class weights: 'auto' (inverse freq), 'none', or comma-separated (default: auto)")
    parser.add_argument("--save", type=str, default=None,
                        help="Path to save trained model (.pt)")
    parser.add_argument("--export_onnx", type=str, default=None,
                        help="Path to export ONNX model")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    return parser.parse_args()


def compute_class_weights(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """计算逆频率类别权重。"""
    counts = torch.zeros(num_classes)
    for c in range(num_classes):
        counts[c] = (labels == c).sum().float()
    # 避免除零
    counts = counts.clamp(min=1.0)
    weights = counts.sum() / (num_classes * counts)
    return weights


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """训练一个 epoch。"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch in dataloader:
        E_list, S, D, agent_mask, chain_lengths, num_ent, Y = [b.to(device) for b in batch]

        optimizer.zero_grad()
        logits = model(E_list, S, D, agent_mask, chain_lengths,
                        num_entities=int(num_ent[0].item()))
        loss = criterion(logits, Y)
        loss.backward()

        # 梯度裁剪
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * Y.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == Y).sum().item()
        total += Y.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    """评估模型。"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for batch in dataloader:
        E_list, S, D, agent_mask, chain_lengths, num_ent, Y = [b.to(device) for b in batch]

        logits = model(E_list, S, D, agent_mask, chain_lengths,
                        num_entities=int(num_ent[0].item()))
        loss = criterion(logits, Y)

        total_loss += loss.item() * Y.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == Y).sum().item()
        total += Y.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(Y.cpu().tolist())

    return total_loss / total, correct / total, all_preds, all_labels


def export_onnx(model, onnx_path, K_max, L_max, N_max, M, device):
    """导出 ONNX 模型。"""
    model.eval()

    # 构造 dummy 输入
    E_list = torch.randn(1, K_max, L_max, N_max, device=device)
    S = torch.randn(1, N_max, M, device=device)
    D = torch.randn(1, N_max, M, device=device)
    agent_mask = torch.ones(1, K_max, device=device)
    chain_lengths = torch.ones(1, K_max, dtype=torch.long, device=device) * 3
    num_entities = torch.tensor([N_max], dtype=torch.long, device=device)

    # 创建包装器以适配 ONNX 导出（num_entities 作为张量输入）
    class OnnxWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, E_list, S, D, agent_mask, chain_lengths, num_entities):
            return self.model(E_list, S, D, agent_mask, chain_lengths,
                               num_entities=int(num_entities.item()))

    wrapper = OnnxWrapper(model)

    torch.onnx.export(
        wrapper,
        (E_list, S, D, agent_mask, chain_lengths, num_entities),
        onnx_path,
        input_names=["E_list", "S", "D", "agent_mask", "chain_lengths", "num_entities"],
        output_names=["logits"],
        dynamic_axes={
            "E_list": {0: "batch"},
            "S": {0: "batch"},
            "D": {0: "batch"},
            "agent_mask": {0: "batch"},
            "chain_lengths": {0: "batch"},
        },
        opset_version=14,
    )
    print(f"  ✅ ONNX 导出完成: {onnx_path}")


def plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_path):
    """绘制训练曲线。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(train_losses, label="Train Loss")
    ax1.plot(val_losses, label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(train_accs, label="Train Acc")
    ax2.plot(val_accs, label="Val Acc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Training & Validation Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  📊 训练曲线: {save_path}")


def main():
    args = parse_args()

    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    # --- 加载数据 ---
    data_path = Path(args.data)
    data = torch.load(str(data_path), map_location="cpu")

    metadata = data.get("metadata", {})
    model_type = metadata.get("model_type", "neural")
    num_classes = metadata.get("num_classes", 4)
    L_max = metadata.get("L_max", 10)
    N_max = metadata.get("N_max", 64)
    M = metadata.get("M", 15)
    K_max = metadata.get("K_max", 5)

    print("=" * 65)
    print(f"  EIA Neural Network Training — EIAMultiAgent ({num_classes}-class)")
    print("=" * 65)
    print(f"  Data:       {data_path}")
    print(f"  L_max:      {L_max}")
    print(f"  N_max:      {N_max}")
    print(f"  M:          {M}")
    print(f"  K_max:      {K_max}")
    print(f"  Classes:    {num_classes}")

    E = data["E"]                    # (N, K_max, L_max, N_max)
    S = data["S"]                    # (N, N_max, M)
    D = data["D"]                    # (N, N_max, M)
    Y = data["Y"].long()             # (N,) 四分类整数标签
    agent_mask = data["agent_mask"]  # (N, K_max)
    chain_lengths = data.get("chain_lengths",
                              torch.ones(E.size(0), K_max, dtype=torch.long))
    num_entities_real = data.get("num_entities_real",
                                  torch.full((E.size(0),), N_max, dtype=torch.long))

    N_samples = E.size(0)
    print(f"  Samples:    {N_samples}")

    # 标签分布
    for c in range(num_classes):
        cnt = (Y == c).sum().item()
        print(f"  Y={c}: {cnt} ({cnt / N_samples:.1%})")

    # --- 类别权重 ---
    if args.class_weights == "auto":
        class_weights = compute_class_weights(Y, num_classes).to(device)
        print(f"  Class weights (auto): {class_weights.tolist()}")
    elif args.class_weights == "none":
        class_weights = None
    else:
        cw = [float(x) for x in args.class_weights.split(",")]
        class_weights = torch.tensor(cw, dtype=torch.float32).to(device)
        print(f"  Class weights (manual): {class_weights.tolist()}")

    # --- 构建 Dataset ---
    dataset = TensorDataset(E, S, D, agent_mask, chain_lengths, num_entities_real, Y)

    # Train/Val 划分
    val_size = int(N_samples * args.val_ratio)
    train_size = N_samples - val_size
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed)
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    print(f"  Train: {train_size}, Val: {val_size}")

    # --- 构建模型 ---
    model = EIAMultiAgent(
        L_max=L_max, N_max=N_max, M=M,
        K_max=K_max, num_classes=num_classes,
        dropout=args.dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params: {total_params:,}")

    # --- 损失函数和优化器 ---
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )

    # --- 训练循环 ---
    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0
    best_state = None

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    print(f"\n  开始训练 (max {args.epochs} epochs, patience={args.patience})...")
    print("-" * 65)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)

        scheduler.step(val_loss)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        if epoch % 5 == 0 or epoch == 1:
            lr = optimizer.param_groups[0]['lr']
            print(f"  Epoch {epoch:3d} | "
                  f"Train Loss={train_loss:.4f} Acc={train_acc:.3f} | "
                  f"Val Loss={val_loss:.4f} Acc={val_acc:.3f} | "
                  f"LR={lr:.2e}")

        # 早停
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\n  ⏹ 早停 at epoch {epoch} (best epoch: {best_epoch})")
                break

    print("-" * 65)

    # 恢复最佳模型
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    # 最终评估
    val_loss, val_acc, all_preds, all_labels = evaluate(model, val_loader, criterion, device)
    print(f"\n  最佳模型 (epoch {best_epoch}):")
    print(f"  Val Loss: {val_loss:.4f}")
    print(f"  Val Acc:  {val_acc:.3f}")

    # 混淆矩阵
    from collections import Counter
    pred_dist = Counter(all_preds)
    label_dist = Counter(all_labels)
    print(f"\n  预测分布: {dict(pred_dist)}")
    print(f"  标签分布: {dict(label_dist)}")

    # Per-class accuracy
    label_names = {0: "CONTINUE", 1: "REPLAN", 2: "SUCCESS", 3: "FAIL"}
    for c in range(num_classes):
        c_mask = [i for i, l in enumerate(all_labels) if l == c]
        if c_mask:
            c_correct = sum(1 for i in c_mask if all_preds[i] == c)
            c_acc = c_correct / len(c_mask)
            print(f"  {label_names.get(c, f'Y={c}')}: {c_acc:.3f} ({c_correct}/{len(c_mask)})")

    # --- 保存模型 ---
    save_dir = data_path.parent
    if args.save:
        save_path = Path(args.save)
    else:
        save_path = save_dir / "eia_multi_agent_model.pt"

    torch.save({
        "model_state_dict": model.state_dict(),
        "model_config": {
            "L_max": L_max,
            "N_max": N_max,
            "M": M,
            "K_max": K_max,
            "num_classes": num_classes,
            "dropout": args.dropout,
        },
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_acc": val_acc,
    }, str(save_path))
    print(f"\n  ✅ 模型保存: {save_path}")

    # --- 绘制训练曲线 ---
    curves_path = save_dir / "eia_neural_training_curves.png"
    plot_training_curves(train_losses, val_losses, train_accs, val_accs, str(curves_path))

    # --- ONNX 导出 ---
    if args.export_onnx:
        onnx_path = Path(args.export_onnx)
    else:
        onnx_path = save_dir / "eia_multi_agent.onnx"

    export_onnx(model, str(onnx_path), K_max, L_max, N_max, M, device)

    print(f"\n  训练完成！")


if __name__ == "__main__":
    main()
