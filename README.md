# robot-ev-charging

基于 **Orbbec Gemini 2、YOLO11-Seg 和 RM75 六维力机械臂**的充电口九孔分割、孔位定位与插装研究项目。

**Gemini 2 采集 → 可见内孔实例分割与椭圆拟合 → 九孔对应与 PnP 诊断 → 控制侧验收**

当前分支 `changchuanyong/seg` 聚焦孔位分割；RealSense D415/D435 的采集、检测框和连续位姿发布保留在 `main` 与仓库旧路径中，不是当前相机。

[快速开始](#快速开始) · [相机与采集](#相机与采集) · [数据集与训练](#数据集与训练) · [复核与评估](#复核与评估) · [目录](#目录) · [项目约定](#项目约定)

## 快速开始

环境：**Windows · Python 3.12 · Conda**。以下命令均在当前检出根目录运行。

```powershell
conda activate ev-charging
```

<details>
<summary>首次使用</summary>

```powershell
conda env create --format environment-yaml -f environment.yml
conda activate ev-charging
python -m pip install --no-deps --no-build-isolation -e .
python -m pip install pyorbbecsdk2==2.1.3
```

环境定义见 [environment.yml](environment.yml)，依赖版本见 [environments/pip.lock.txt](environments/pip.lock.txt)。Python 3.12.16，NumPy 2.4.3；`pyorbbecsdk2` 2.1.3 提供 `pyorbbecsdk` 模块。`artifacts/` 不在 Git 中；若本机已有解压的 Orbbec SDK，可把它加入 `PYTHONPATH`。

</details>

**先确认当前检出**：`python -m ev_charging...` 运行的是 editable 安装指向的检出。

```powershell
python -c "import ev_charging; print(ev_charging.__file__)"
```

输出不是当前检出的 `src\ev_charging\__init__.py` 时，先在该检出执行 editable 安装，或临时设置 `$env:PYTHONPATH = "$PWD\src;$env:PYTHONPATH"`。

| 步骤 | 命令 | 完成标志 |
| --- | --- | --- |
| ① 实时诊断 | `python -m ev_charging.vision.locate.gemini2_probe --output artifacts/hole_segmentation/gemini2_live_v2 --live` | 窗口持续显示叠加图；Esc / Ctrl+C 结束 |
| ② 采集批次 | `python -m ev_charging.capture.gemini2_group --output artifacts/hole_segmentation/gemini2_batch_20261209 --group gemini2_mid_20261209 --split train --condition "室内白光，镜头正对，距离约 0.3 m"` | 新目录含 `rgb_*.jpg` 与 `manifest.json` |
| ③ 训练 | `python -m ev_charging.training.train_holes --data dataset/vision/hole_segmentation/dataset.yaml` | `runs/<本轮>/weights/best.pt` |
| ④ 评估 | `python -m ev_charging.vision.evaluation.evaluate_hole_ellipses --model-registry config/vision_hole_segmentation_model.json --output artifacts/hole_segmentation/ellipse_eval_20261209.json` | 新 JSON；需先人工确认 val 复核 |

- Gemini 2 命令不需要 `ev_charging.vision.launch`，也不要加 `--depth`。
- `--output` 必须是尚不存在的新目录；程序默认不驱动机器人。

## 脚本

`scripts/` 下的 `.sh` 会自动把当前检出和打包的 Orbbec SDK 加入 `PYTHONPATH`，需要先 `conda activate ev-charging`。Git Bash 和 WSL 都可运行；WSL 下会自动调用 Windows 的 `ev-charging` Python，找不到时用 `PYTHON=/mnt/c/.../python.exe` 指定。

```bash
bash scripts/seg-live.sh                 # 持续诊断，Esc / Ctrl+C 结束
bash scripts/seg-capture.sh               # 默认采集：新目录、group=gemini2_<时间>、train
bash scripts/seg-train.sh                 # 默认数据集训练
bash scripts/seg-train.sh <数据 YAML> --prepare-only
bash scripts/seg-eval.sh                  # 评估到带时间戳的新 JSON
bash scripts/seg-review.sh                # 椭圆人工复核
bash scripts/seg-runs.sh                  # 训练 run 的 KEEP/ARCHIVE 清单，只读
```

所有脚本都可以不带参数直接运行；额外参数会覆盖默认值，例如 `bash scripts/seg-capture.sh --group my_group --condition "室内白光"`。

`seg-runs.sh` 不删除任何内容；它按 active 进程、最新完成、Git 跟踪、配置引用和内置 keep 集给出建议。需要指定解释器时设置 `PYTHON=/path/to/python`。

## 相机与采集

当前相机：**Orbbec Gemini 2**，本机 SN `AY69663001W`，USB 2.0，RGB 1280×720 MJPG 30 fps，只采 RGB；内参来自 SDK，`validated: false`，不需要管理员权限，设备数必须恰好 1 台。

```powershell
# 持续诊断：Esc / Ctrl+C 结束
python -m ev_charging.vision.locate.gemini2_probe --output artifacts/hole_segmentation/gemini2_live_v2 --live

# 15 帧诊断；--show 开窗，默认离屏
python -m ev_charging.vision.locate.gemini2_probe --output artifacts/hole_segmentation/gemini2_check_v3 --show

# 采集一批 RGB；输出 rgb_XX.jpg + manifest.json
python -m ev_charging.capture.gemini2_group --output artifacts/hole_segmentation/gemini2_batch_20261209 --group gemini2_mid_20261209 --split train --condition "室内白光，镜头正对，距离约 0.3 m"
```

- `--live` 持续采集并显示，保存首帧 `rgb_00.jpg` / `overlay_00.jpg` 和 `intrinsics.json`；`report.json` 记录最近 200 帧摘要。
- 默认和 `--show` 采集 15 帧，逐帧写 `rgb_*.jpg`、`overlay_*.jpg`、`report.json`。
- [realsense_segmentation.json](config/realsense_segmentation.json) 的相机字段是历史字段；Gemini 2 路径只读模型、布局和几何配置。
- 诊断只读；不发布控制位姿，不授权机器人运动。

## 数据集与训练

主数据集：[dataset/vision/hole_segmentation/dataset.yaml](dataset/vision/hole_segmentation/dataset.yaml)（唯一数据集；group-aware 85 train / 14 val，`0: hole`；clean 122 / 11；34 quarantine / 6 duplicates，非独立验证）。

- `dataset.yaml` 是当前 map90 训练用的 group-aware 划分；`dataset_clean.yaml` 保留去重后的 122 / 11 划分用于对比。
- `manifest.json` 记录 139 张导出图和 263 份标注（139 导出 + 124 草稿）；`group_manifest.json` 保留 133 行分组清单和 34 张 quarantine。

- 现有数据来自 D415 图库；Gemini 2 批次是新采集组，不能和旧组混在同一划分。
- 目标是“可见内孔区域”；外圈、安装孔和孔口端面不算分割目标。

```powershell
# 校验数据，不加载权重
python -m ev_charging.training.train_holes --data dataset/vision/hole_segmentation/dataset.yaml --prepare-only

# 按 config/train_holes.json 训练
python -m ev_charging.training.train_holes --data dataset/vision/hole_segmentation/dataset.yaml

# 微调示例（参数取自当前中距离实验）
python -m ev_charging.training.train_holes --data dataset/vision/hole_segmentation/dataset_clean.yaml --weights runs/hole_seg_final40/weights/best.pt --output runs/hole_seg_ft_20261209 --epochs 12 --imgsz 960 --batch 8 --lr0 0.0001 --mask-ratio 2 --mosaic 0
```

- `--data` 必填；`--config` 默认 [train_holes.json](config/train_holes.json)；`--weights` 默认 `yolo11n-seg.pt`；`--prepare-only` 只校验数据。
- 当前孔位分割模型：[vision_hole_segmentation_model.json](config/vision_hole_segmentation_model.json) → `runs/hole_seg_map90_960_r2_train_refit_e100_s0/weights/best.pt`，14 张 map90 fixed standard dev val，mask mAP50 0.995 / mAP50-95 0.8153，非独立。
- 训练写出 `training_report.json`、`weights/best.pt`、`vision_hole_segmentation_model.json`；发布时把本轮注册表复制到 `config/` 并核对 SHA256。

<details>
<summary>把 Gemini 2 批次并入图库</summary>

```powershell
python -m ev_charging.datasets.vision.prepare_port_library --source artifacts/hole_segmentation/gemini2_batch_20261209 --review artifacts/port_library_review.html
python -m ev_charging.datasets.vision.training_library annotate --review-json "已导出的框标注.json"
python -m ev_charging.datasets.vision.dataset_split --list-pending
python -m ev_charging.datasets.vision.dataset_split --assign-group "<上一步打印的 group>" --split train
python -m ev_charging.datasets.vision.prepare_holes --annotate-train --output dataset/vision/hole_segmentation
python -m ev_charging.datasets.vision.prepare_holes --export --output dataset/vision/hole_segmentation
```

`prepare_holes` 用图库检测框裁 ROI 并生成 AI 辅助多边形；不足 9 个孔口的图像标记为 `excluded`。`--annotate-train` 会重写目标目录的 train 标注，扩充前先备份。

</details>

## 复核与评估

```powershell
# 人工复核椭圆；默认数据集 hole_segmentation
python -m ev_charging.review.review_hole_ellipses

# 比较 mask-only 与边缘细化中心；需人工确认的 val 行
python -m ev_charging.vision.evaluation.evaluate_hole_ellipses --model-registry config/vision_hole_segmentation_model.json --output artifacts/hole_segmentation/ellipse_eval_20261209.json
```

- 复核页面逐孔确认 `visible` / `missing`；填写复核人后保存为 `reviewed`，结果在 `artifacts/hole_segmentation/human_ellipse_reviews/`。
- 评估只读 `review_status: reviewed` 且 `split: val` 的行；`--output` 必须是新文件。
- `--help` 查看 `prepare_holes`、`expand_holes`、`training_library`、`prepare_port_library` 参数。

## 目录

```text
src/ev_charging/capture/gemini2_group.py       # Gemini 2 采集
src/ev_charging/vision/locate/gemini2_probe.py  # 实时诊断
src/ev_charging/training/train_holes.py         # YOLO11-Seg 训练
src/ev_charging/review/review_hole_ellipses.py  # 椭圆复核
config/  dataset/vision/  runs/  artifacts/  docs/  scripts/
```

## 项目约定

- **分支**：`changchuanyong/seg` 是孔位分割与 Gemini 2 工作；`main` 保留 RealSense 采集、检测框和连续位姿发布。
- **数据与权重**：源码、配置、`dataset/vision/`、`yolo11n-seg.pt` 和 `runs/*/weights/{best,last}.pt` 纳入 Git；`artifacts/`、`.cache/` 和其他训练产物忽略，规则见 [.gitignore](.gitignore)。
- **验证范围**：孔位标注为 AI 辅助，没有人工分割真值；val 是开发验证集，不是独立测试。诊断、开发指标和仿真不代表真实九孔精度或插装效果。

## 旧 RealSense 路径

| 用途 | 命令 |
| --- | --- |
| 预览 / 保存 RGB+深度 | `python -m ev_charging.vision.launch ev_charging.capture.preview --depth` |
| 仅 RGB 采集 | `python -m ev_charging.vision.launch ev_charging.capture.collect` |
| 连续位姿发布 | `python -m ev_charging.vision.launch ev_charging.vision.locate.run` |
| 补同步入库 | `python -m ev_charging.capture.intake` |

这些入口需要 RealSense 相机，当前机器没有；`ev_charging.vision.launch` 申请 `SeSecurityPrivilege`，可能弹出 UAC。相关配置：`config/d415.json`、`config/data_capture_d435.json`、`config/realsense_config.json`。

## 常见问题

| 现象 | 检查 |
| --- | --- |
| `No module named 'ev_charging'` | 确认 `conda activate ev-charging` 和当前检出的 editable 安装 |
| 运行了另一个检出的代码 | `python -c "import ev_charging; print(ev_charging.__file__)"`；必要时设 `$env:PYTHONPATH="$PWD\src;$env:PYTHONPATH"` |
| `No module named 'pyorbbecsdk'` | `python -m pip install pyorbbecsdk2==2.1.3`，或把已解压 SDK 加入 `PYTHONPATH` |
| `Expected one Orbbec camera, found 0` | 检查 USB；Gemini 2 必须恰好一台 |
| 诊断全部 `target_not_detected` | 检查取景和距离；现有模型以 D415 图库训练，Gemini 2 有域差 |
| 训练被拒绝 | 检查多边形标签、train/val 重复、空 split 和分组冲突 |
