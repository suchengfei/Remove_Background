# Remove Background

基于点云深度差分的前景/背景分割项目。本仓库当前打包的是 **传统图割方案**：先将背景点云和待处理点云投影为深度图，计算深度差分图，再使用 graph cut 将变化区域分割为前景 mask。

后续会继续补充基于深度学习的 remove background 方案。

## 项目结构

```text
.
├── diff.py                    # PCD 点云到深度差分图的生成脚本
├── graph_cut.py               # baseline graph cut 分割算法
├── graph_cut_final（op）.py    # 最终优化版：自适应阈值 + 条件后处理
├── evaluate.py                # mask 与 refine mask 的指标评估脚本
├── requirements.txt           # Python 依赖
└── utils/
    ├── depth.py               # 点云到深度栅格的转换
    └── io.py                  # PCD 读取与 PNG 保存工具
```

数据目录不随代码包提交，默认使用如下布局：

```text
point_cloud/
├── train/
│   ├── 1/
│   │   ├── background.pcd
│   │   ├── cloud_1.pcd
│   │   ├── diff_1.png
│   │   ├── mask_diff_1.png
│   │   └── refine_mask_diff_1.png
│   └── ...
└── test/
    ├── 1/
    └── ...
```

## 环境依赖

建议使用 Python 3.10+。

```bash
pip install -r requirements.txt
```

主要依赖：

- `numpy`
- `Pillow`
- `PyMaxflow`

## 传统方案流程

### 1. 生成深度差分图

`diff.py` 会读取每个样本目录下的 `background.pcd` 和 `cloud_*.pcd`，将点云投影为 XY 平面上的深度栅格，并在共同像素位置计算：

```text
diff = depth_cloud - depth_background
```

输出：

- `diff_N.npy`：差分点数据，格式为 `[x, y, diff]`
- `diff_N.png`：8-bit 灰度差分图

运行 train：

```bash
python diff.py --base point_cloud/train
```

运行 test：

```bash
python diff.py --base point_cloud/test
```

### 2. Baseline Graph Cut

`graph_cut.py` 是 baseline 版本。算法步骤：

1. 从 `diff_*.png` 中随机采样前景种子和背景种子。
2. 构建 4 邻接像素网格图。
3. 相邻像素边权使用灰度差异计算：

```text
w = max(d0 - |vi - vj|, 0) / d0
```

4. 使用 max-flow/min-cut 得到二值前景 mask。
5. 输出 `mask_diff_N.png`。

运行：

```bash
python graph_cut.py --base point_cloud/train
python graph_cut.py --base point_cloud/test
```

### 3. Optimized Graph Cut

`graph_cut_final（op）.py` 是最终传统优化版，在 baseline 基础上加入：

- 每张图自适应前景/背景种子阈值；
- 针对异常前景扩张的条件后处理；
- `--no-post` 开关，用于关闭后处理做对照实验。

运行：

```bash
python "graph_cut_final（op）.py" --base point_cloud/train
python "graph_cut_final（op）.py" --base point_cloud/test
```

关闭后处理：

```bash
python "graph_cut_final（op）.py" --base point_cloud/train --no-post
```

## Optimized 版本参数说明

### 自适应阈值

```python
ADAPTIVE_PERCENTILE = 35.0
ADAPTIVE_MIN = 3.0
ADAPTIVE_MAX = 30.0
```

阈值计算方式：

```text
threshold = clip(percentile(image, 35), 3, 30)
threshold = max(threshold, DEPTH_THRESHOLD)
```

作用：针对背景整体偏亮的图像，提高种子划分阈值，减少错误前景种子。

### 条件后处理

后处理只在检测到“前景异常扩张”时触发，不按图片编号特判。

触发参数：

```python
POST_TRIGGER_FG_RATIO = 0.63
POST_TRIGGER_P35_MIN = 3.0
POST_TRIGGER_P40_MAX = 12.0
```

含义：

- `POST_TRIGGER_FG_RATIO`：预测前景占比超过 63% 时，认为可能存在大面积误并入。
- `POST_TRIGGER_P35_MIN`：35% 分位数至少为 3，排除大量纯黑背景样本。
- `POST_TRIGGER_P40_MAX`：40% 分位数不超过 12，定位低/中强度背景偏多的异常场景。

清理阈值参数：

```python
POST_CUTOFF_PERCENTILE = 45.0
POST_CUTOFF_OFFSET = 7.0
POST_CUTOFF_MIN = 18.0
POST_CUTOFF_MAX = 24.0
```

清理阈值计算方式：

```text
raw_cutoff = percentile(image, 45)
cutoff = clip(raw_cutoff + 7, 18, 24)
```

执行操作：

```text
将预测前景中 image <= cutoff 的像素置为背景
```

该后处理主要解决第 24 张训练图像中大面积低/中强度背景被 graph cut 错误吸收到前景的问题。

## 指标评估

`evaluate.py` 默认评估预测 mask：

```text
mask_diff_N.png
```

和人工修正/标注 mask：

```text
refine_mask_diff_N.png
```

运行：

```bash
python evaluate.py --base-path point_cloud/train --results-root results/train_eval
python evaluate.py --base-path point_cloud/test --results-root results/test_eval
```

输出：

- `summary.json`
- `report.txt`
- `per_image_metrics.csv`

## 当前实验结果

### graph_cut_final（op）.py

train：

| 指标 | 数值 |
|---|---:|
| Macro Recall | 0.982158 |
| Macro Precision | 0.988409 |
| Macro F1 | 0.985213 |
| Micro Recall | 0.992716 |
| Micro Precision | 0.991376 |
| Micro F1 | 0.992045 |

test：

| 指标 | 数值 |
|---|---:|
| Macro Recall | 0.992154 |
| Macro Precision | 0.995048 |
| Macro F1 | 0.993587 |
| Micro Recall | 0.993083 |
| Micro Precision | 0.997808 |
| Micro F1 | 0.995440 |

重点优化样本：

| 样本 | Recall | Precision | F1 |
|---|---:|---:|---:|
| train/24 | 0.948567 | 0.962618 | 0.955541 |

第 24 张图像的 precision 从约 0.72 提升到 0.9626，显著减少了 false positive。

## 后续计划

- 将传统 graph cut 方案作为 baseline。
- 增加基于深度学习的 remove background 方案。
- 统一传统方案和深度学习方案的输入、输出、评估接口。
- 增加更多数据集划分和可复现实验配置。
