# RemoveBackground C++ 点云去背景工具

这是一个可直接在 Windows 上运行的点云去背景工具。输入待处理点云 `cloud_N.pcd` 和同一坐标系下的完整背景点云 `background.pcd`，程序将输出深度差图、前景掩膜、去噪后的总工件点云和按二维连通区域拆分的多个工件点云。

交付包不需要 Python、NumPy、OpenCV、PCL 或 PyMaxflow。完整使用说明见 [USER_GUIDE.md](USER_GUIDE.md)。

## 快速使用

```text
D:\MyData\18\
├── cloud_18.pcd
└── background.pcd
```

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\cpp\run_sample.ps1 `
  -SampleDir D:\MyData\18 `
  -MinComponentPixels 5000
```

输出写回样本目录：

```text
diff_18-c.npy
diff_18-c.png
mask_diff_postprocessed_18-c.png
mask_diff_postprocessed_18-c_clean.png
workpieces\
├── workpiece_all.pcd
├── workpiece_1.pcd
├── workpiece_2.pcd
└── workpieces.json
```

## 最终默认分割参数

该组合已在 1–32 号样本上验证：

| 参数 | 默认值 | 说明 |
|---|---:|---|
| 种子阈值 | `max(5, P35)` | `P35` 是深度差图的第 35 百分位数。 |
| `d0` | `10` | 相邻深度差平滑尺度。 |
| `n-seeds` | `200` | 前景、背景各自采样的种子数。 |
| `max-pixels` | `200000` | 图割最大处理像素数。 |
| `seed` | `0` | 固定随机种子。 |
| `repair-radius` | `50 px` | 默认 `PixelSize=5 mm` 时为 250 mm。 |
| `max-hole-area` | `200000 px` | 最大可修复缺失区域。 |
| `final-close-radius` | `0` | 不额外执行最终闭运算。 |
| `MinComponentPixels` | `5000 px` | 去除小连通域；若全部区域均较小则保留原掩膜。 |

## 输入要求与限制

- cloud 与 background 必须具有相同世界坐标系、单位和采集视角，且包含 `x/y/z` 字段。
- 程序不执行点云配准、平移或旋转补偿。
- 工件与背景在深度差图上不可分时，图割不能恢复不存在的判别信息。
- 输出点均来自原始 cloud；流程不会生成已经缺失的三维工件点。
- 分件依据二维掩膜的 8 邻域连通性，而非语义识别；请在配准前可视化检查输出。