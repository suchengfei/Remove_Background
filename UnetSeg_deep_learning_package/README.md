# UnetSeg Deep Learning Background Removal

基于 UNet 的点云前景/背景分割方案。该方案将 3D 点云数据转换为多通道 2D 表示，再使用 UNet 进行像素级语义分割，输出工件/前景 mask。

本包只包含深度学习方案代码，不包含原始点云、训练数据、模型权重和实验输出。数据和权重文件体积较大，建议单独管理。

## 项目结构

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── generate_unet_training_data.py
│   ├── generate_unet_training_data_dense_diff1.py
│   ├── refine_masks_with_napari.py
│   ├── train_unet.py
│   ├── infer_unet.py
│   └── unet_common.py
├── scripts/
│   ├── diagnose_segmentation.py
│   ├── plan_b_3d_segmentation.py
│   └── plan_b_3d_segmentation_v2.py
└── 3D/
    └── scripts/
        └── plan_b_3d_segmentation.py
```

## 方案概述

整体流程分为四步：

1. 生成 UNet 训练数据
   - 读取背景点云/深度图和工件点云。
   - 将 3D 点云投影为 2D 深度图。
   - 构建多通道输入图像。
   - 生成初始伪标签 mask。

2. 人工修正 mask
   - 使用 `napari` 对自动生成的伪标签进行人工精修。
   - 输出 `mask255_refined/*.png`。

3. 训练 UNet
   - 使用 `.npy` 多通道输入和精修 mask 训练分割模型。
   - 损失函数包含 BCE、Dice loss，以及可选边界辅助头。

4. 模型推理
   - 对单张 `.npy`、目录或 dataset root 做滑窗推理。
   - 输出二值 mask、概率图 PNG 和概率图 `.npy`。

## 数据格式

默认训练数据目录：

```text
dataset_root/
├── images/
│   ├── sample_001.npy
│   └── ...
├── mask255/
│   ├── sample_001.png
│   └── ...
└── mask255_refined/
    ├── sample_001.png
    └── ...
```

其中：

- `images/*.npy`：HWC 格式多通道图像，通常为 `(1024, 1024, C)`，`float32`，数值范围 `[0, 1]`。
- `mask255/*.png`：自动生成的伪标签，0/255 二值图。
- `mask255_refined/*.png`：人工修正后的训练标签，0/255 二值图。

增强版数据生成脚本支持 4 通道输入：

| 通道 | 含义 |
|---|---|
| 1 | 背景深度 |
| 2 | 工件深度 |
| 3 | 稠密深度差分 |
| 4 | 强法向量边缘 |

训练时可通过 `--channel-indices` 选择输入通道，例如：

```bash
--channel-indices 1,2,3,4
--channel-indices 1,3
```

## 安装依赖

建议 Python 3.10+。

```bash
pip install -r requirements.txt
```

PyTorch 建议按实际 CUDA 版本从官方源安装。例如：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

若仅做 mask 人工修正，需要额外安装 GUI 依赖：

```bash
pip install napari[all]
```

## 运行示例

### 1. 生成 4 通道训练数据

```bash
python src/generate_unet_training_data_dense_diff1.py \
  --excel data/background_workpiece.xlsx \
  --output-dir data/unet_data_dense_diff \
  --diff-fill-window-size 21
```

### 2. 人工修正 mask

```bash
python src/refine_masks_with_napari.py \
  --dataset-root data/unet_data_dense_diff
```

### 3. 训练 UNet

```bash
python src/train_unet.py \
  --dataset-root data/unet_data_dense_diff \
  --val-dataset-root data/val_data_dense_diff \
  --channel-indices 1,2,3,4 \
  --epochs 200 \
  --batch-size 4 \
  --rotate90-prob 0.7 \
  --edge-aux-weight 0.4 \
  --boundary-weight 4.0 \
  --boundary-kernel-size 5 \
  --hard-region-kernel-size 15 \
  --foreground-weight 1.5 \
  --background-negative-weight 2.0 \
  --background-edge-threshold 0.2 \
  --output-dir runs/unet_dense
```

训练输出目录示例：

```text
runs/unet_dense/run_YYYYMMDD_HHMMSS/
├── last.pt
├── best_train.pt
├── best_val.pt
├── best_combined.pt
├── history.csv
├── config.json
├── train_pairs.txt
└── val_pairs.txt
```

### 4. 推理

```bash
python src/infer_unet.py \
  --checkpoint runs/unet_dense/run_xxx/best_combined.pt \
  --input-path data/unet_data_dense_diff \
  --channel-indices 1,2,3,4 \
  --threshold 0.5 \
  --output-dir outputs/inference
```

输出：

```text
outputs/inference/
├── masks/
├── probabilities/
└── probabilities_npy/
```

## 核心脚本说明

| 文件 | 作用 |
|---|---|
| `src/generate_unet_training_data.py` | 基础版训练数据生成，主要构建 3 通道输入 |
| `src/generate_unet_training_data_dense_diff1.py` | 增强版训练数据生成，构建 4 通道输入 |
| `src/refine_masks_with_napari.py` | 使用 napari 手动修正 mask |
| `src/train_unet.py` | UNet 训练入口 |
| `src/infer_unet.py` | UNet 滑窗推理入口 |
| `src/unet_common.py` | UNet 网络结构和公共工具函数 |
| `scripts/*.py` | 3D 分割诊断和 Plan B 后处理/实验脚本 |

## 与传统方案的关系

传统 graph cut 方案适合作为 baseline，优点是无需训练、逻辑可解释；UNet 方案利用多通道深度/边缘特征学习复杂边界，适合进一步提升泛化能力和复杂场景表现。

建议仓库组织：

```text
Remove-background/
├── traditional_graph_cut/
└── deep_learning_unet/
```

本包可作为 `deep_learning_unet/` 上传。

## 打包说明

本次打包排除了：

- 原始点云数据：`data_test/`
- 训练集/验证集生成结果
- 模型权重：`*.pt`, `*.pth`, `*.ckpt`
- 推理输出和实验输出
- Python 缓存和 IDE 配置

这些内容建议通过数据盘、对象存储或 Git LFS 单独管理。
