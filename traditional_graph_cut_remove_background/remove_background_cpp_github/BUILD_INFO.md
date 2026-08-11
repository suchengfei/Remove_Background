# GitHub 上传包说明

- 内容：C++17 源码、Windows 预编译 `bin/remove_background.exe`、PowerShell 运行脚本、第三方声明、README 与用户指南。
- 不包含：用户点云、验证数据、分割 mask、工件点云、消融结果、构建目录和临时文件。
- 默认分割参数：自适应种子阈值 `max(5, P35)`、`d0=10`、`n-seeds=200`、`max-pixels=200000`、`seed=0`、`repair-radius=50`、`max-hole-area=200000`、`final-close-radius=0`、`MinComponentPixels=5000`。
- 构建：`powershell -NoProfile -ExecutionPolicy Bypass -File .\cpp\build.ps1 -Configuration Release`。
- 运行：`powershell -NoProfile -ExecutionPolicy Bypass -File .\cpp\run_sample.ps1 -SampleDir D:\MyData\18 -MinComponentPixels 5000`。
- 许可证：本包未附加项目许可证；如计划公开发布，请由项目负责人确定许可证后再添加 `LICENSE` 文件。