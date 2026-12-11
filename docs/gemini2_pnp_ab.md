# Gemini 2：固定孔点的 PnP 几何对照

本工具只生成离线诊断，不修改控制配置、不连接设备、不授权运动。

```powershell
$env:PYTHONPATH = 'src'
python -m ev_charging.vision.evaluation.gemini2_pnp_ab freeze `
  artifacts/hole_segmentation/gemini2_close `
  artifacts/hole_segmentation/gemini2_check_2 `
  artifacts/hole_segmentation/gemini2_check_20261209 `
  artifacts/hole_segmentation/gemini2_target `
  --output artifacts/pnp_ab_new
python -m ev_charging.vision.evaluation.gemini2_pnp_ab compare `
  artifacts/pnp_ab_new/points.json --output artifacts/pnp_ab_new/ab_report.json
```

`freeze` 要求具备 `report.json`、`intrinsics.json` 和报告逐行列出的原图，不能使用不含帧文件名的 live 尾帧报告。原图解码后按探针的 SDK 参数校正一次，冻结孔名和校正坐标，输出孔名叠图。`compare` 校验原图及相机记录哈希；用相同像点和校正内参分别拟合 `charging_port_model.csv` 与 `geometry_cad_socket_openings.json`，同时运行同求解路径 SQPnP + LM 作为对照。报告记录全点残差、旋转、平面 IPPE 正深度候选及两种模型下 DC 双孔中点的位置差。位置差和转角差是估计之间的差，不是误差。IPPE 候选列表不是控制拒绝阈值。

Gemini 2 诊断默认配置现在使用三层几何，重新运行 `freeze` 可能改变孔位筛选结果。复核下表请直接使用已冻结的 `points_visual_check.json`；如需重新提取历史平面基线，请通过 `freeze --config` 传入独立配置副本，并仅将副本的 `geometry_reference` 设为 `null`。

## 2026-12-11 离线结果

本地文件：`artifacts/pnp_ab_20261211/ab_report.json`，输入 `points_visual_check.json` 与 `points.json` 的坐标完全一致；仅将 `gemini2_close` 的 15 帧标为助手叠图核对过孔名和可见孔口，未人工重标中心或验证孔口深度。其余帧为自动对应。60 帧中有 42 帧至少 7 孔且两种模型均完成拟合，不代表通过控制验收。

| 批次 | 配对帧 | 生产求解路径 RMS 中位数（平面 → 三层） |
| --- | ---: | ---: |
| `gemini2_close` | 15/15 | 2.92 → 1.47 px |
| `gemini2_check_2` | 12/15 | 7.25 → 3.32 px |
| `gemini2_check_20261209` | 15/15 | 8.60 → 3.81 px |
| `gemini2_target` | 0/15 | — |

使用同一 SQPnP + LM 路径，42/42 帧仍是三层残差较低（总体中位数 7.16 → 3.26 px）。`gemini2_close` 的 14/15 帧有一个保留正深度、与赢家相差约 24–27° 的平面 IPPE 候选，RMS 仅高 0.44–0.64 px。斜视批次 `gemini2_check_20261209` 的平面解在 `rgb_03.jpg` 到 `rgb_04.jpg` 变动约 81°，同时输入由 7 孔变为 9 孔，不能归因于求解器单一因素。

现有批次没有独立 6D 真值，且 SDK 内参及三层实物几何未独立验证。结论只支持优先实测三层几何和建立外部参考，不支持切换控制默认值或把重投影改善表述为实机精度提升。
