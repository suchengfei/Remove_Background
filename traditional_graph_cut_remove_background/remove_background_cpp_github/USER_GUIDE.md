# RemoveBackground C++ 用户指南

## 1. 输入数据

每个样本目录需要：

```text
D:\MyData\18\
├── cloud_18.pcd       # 待分割点云
└── background.pcd     # 完整背景点云
```

两个 PCD 必须包含 `x`、`y`、`z` 字段，并处于相同世界坐标系、单位和采集视角。程序不做配准；若两份点云存在平移或旋转误差，须先在外部对齐。

## 2. 单样本处理

在包根目录执行：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\cpp\run_sample.ps1 `
  -SampleDir D:\MyData\18 `
  -MinComponentPixels 5000
```

流程依次为：

1. `diff`：生成 `diff_18-c.npy` 和 `diff_18-c.png`。
2. `graph-cut`：执行图割、强度后处理和缺失区域修复，生成 `mask_diff_postprocessed_18-c.png`。
3. `clean-mask`：按 8 邻域删除小连通域，生成 `mask_diff_postprocessed_18-c_clean.png`。
4. `split-workpieces`：导出 `workpiece_all.pcd`、各 `workpiece_N.pcd` 和 `workpieces.json`。

## 3. 默认分割参数

| 参数 | 默认值 |
|---|---:|
| 自适应种子阈值 | `max(5, P35)` |
| `d0` | `10` |
| `n-seeds` | `200` |
| `max-pixels` | `200000` |
| `seed` | `0` |
| `repair-radius` | `50 px` |
| `max-hole-area` | `200000 px` |
| `final-close-radius` | `0` |
| `PixelSize` | `5 mm` |
| `MinComponentPixels` | `5000 px` |

`repair-radius=50 px` 在默认 `PixelSize=5 mm` 时对应 250 mm。正常使用建议保持该组合。显式传入 `--seed-threshold N` 会关闭自适应逻辑，仅用于诊断。

## 4. 常用调整

若需要保留小工件，可降低或关闭去小连通域：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\cpp\run_sample.ps1 `
  -SampleDir D:\MyData\18 `
  -MinComponentPixels 0
```

若更改 `PixelSize`，diff、Graph Cut、掩膜回映和工件导出必须全程使用同一值。

## 5. 批处理

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\cpp\run_all_samples.ps1 `
  -BaseDir D:\MyData\all `
  -MinComponentPixels 5000
```

批处理只处理名称为数字、且包含对应 `cloud_N.pcd` 与 `background.pcd` 的子目录。

## 6. 结果解释与边界

- 白色 mask 像素（255）为保留区域，黑色（0）为背景。
- 输出点均从原始 `cloud_N.pcd` 中筛选，保留原始 PCD 字段。
- 分件按二维掩膜 8 邻域连通性、区域面积由大到小编号；编号不代表零件型号。
- 被掩膜切断的同一真实工件会被拆为多个文件，残留的大背景区域也可能被导出，应在配准前检查。
- 若工件与背景在深度差图上不可区分，或输入 cloud 已丢失工件点，当前流程无法恢复这些信息。

## 7. 从源码重建（可选）

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\cpp\build.ps1 `
  -Configuration Release
```

需要 Windows、CMake 3.20+ 和 C++17 编译器。生成程序位于 `cpp\build\remove_background.exe`。