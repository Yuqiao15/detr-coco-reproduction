# DETR-R50 on COCO val2017

复现 Carion 等人在 [ECCV 2020 论文](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123460205.pdf)中报告的标准 DETR-R50 检测结果，检查把最高分为“无目标”的查询一律删掉会改变多少 AP。只运行发布权重的推理与评估，未从头训练。应用程序版本 v1.0。

## 方法

- 使用 [DETR 作者仓库的固定提交](https://github.com/facebookresearch/detr/tree/29901c51d7fe8712168b8d0d64351170bc0f83e0)和 [R50 权重](https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth)。下载后的作者代码保持原样。通过作者的模型构建、验证变换、批填充、`engine.evaluate`、`PostProcess` 和 `CocoEvaluator` 完成实验。启动时用 `weights=None` 跳过重复的 ImageNet 权重下载，再严格加载完整 DETR 参数。
- A 组直接保存作者返回的分数、类别和边界框。所有 92 个分类值参与 softmax 后才选得分最高的前景类别。B 组仅移除全部类别中得分最高者为“无目标”的查询。两组共享同一轮前向结果。主实验不设分数门槛，不另加 NMS。
- 使用 [COCO val2017](https://cocodataset.org/#download) 全部 5,000 个图像 ID，`bbox` 模式按原 80 个类别评价。分档实验对两组另加相同的前景分数下限，直接调用 [pycocotools](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)。
- 这里的脚本负责验证集入口、记录中间输出、组织对照实验、复查和绘图。模型、训练匹配、坐标变换和 COCO 评价均调用上游实现。

## 安装

使用 Python 3.11。以下为 Windows PowerShell 示例，命令从解压后的项目根目录执行。建议可用磁盘空间至少 12 GB。数据、权重与上游源码下载约 1.24 GB，首次安装依赖另计。仅生成图表时需要微软雅黑、思源黑体或 Noto Sans CJK SC 等中文字体。

```powershell
py -3.11 -m venv .runtime-detr/venv
$py = ".\.runtime-detr\venv\Scripts\python.exe"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONUTF8 = "1"
$env:PIP_CACHE_DIR = "$PWD\.runtime-detr\cache\pip"
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements.txt
& $py -m pip check
```

若使用 NVIDIA GPU，请将上面的 CPU 安装命令替换为 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)给出的匹配组合。在同一虚拟环境内安装。示例运行环境为 Python 3.11、PyTorch 2.15.0+cu134、torchvision 0.29.2+cu134、pycocotools 2.0.11。其他环境的浮点数、排序和耗时可能略有差异。Linux 可改用 `python3.11 -m venv .runtime-detr/venv`，随后使用该环境的 `bin/python`。

## 运行

```powershell
& $py src/prepare.py
& $py src/check_env.py
& $py src/infer.py --limit 100 --batch 2
& $py src/evaluate.py A --limit 100
& $py src/evaluate.py B --limit 100
& $py src/verify.py --limit 100
```

`prepare.py` 只解压验证集图片与目标检测标注。所有文件先核对字节数与 SHA-256。若使用离线缓存，将 `detr-source.zip`、`annotations_trainval2017.zip` 和 `val2017.zip` 放在 `.runtime-detr/downloads/`，将 `detr-r50-e632da11.pth` 放在 `.runtime-detr/weights/`，运行 `src/prepare.py --local`。下载地址和校验值见 `src/prepare.py`、`src/project.py`。遇到校验失败时请核实下载来源和文件长度。

100 张试跑按图像 ID 升序取样，只用于验证流程。下面是论文对照所用的全量命令。默认有 CUDA 时使用单卡，否则使用 CPU。可为推理命令加 `--device cpu`。每批 2 张，使用 FP32，随机种子为 0。

```powershell
& $py src/infer.py --batch 2
& $py src/evaluate.py A
& $py src/evaluate.py B
& $py src/verify.py
& $py src/fig_data.py
& $py src/fig_matching.py
& $py src/fig_metrics.py
& $py src/fig_cases.py
& $py src/sensitivity.py
```

每条命令成功后再进行下一步。已经有完整的 `results/full/run.json` 和 `raw/` 时可从两次评价开始，仍需要对应作者源码和标注。重复运行会覆盖同名结果，另做实验前请先备份。推理启用观察钩子保存每图 100 个查询。关闭辅助损失输出，保留最终解码层。正式数据默认不隐藏低分框，示例图仅标出所讨论的查询与参照框。

## 产物与核验

| 相对位置 | 内容 |
| --- | --- |
| `results/inputs.json`、`environment.json` | 文件来源、校验值、运行设备与依赖 |
| `results/pilot_100/`、`results/full/` | 独立的试跑和全量记录 |
| `results/full/raw/` | 分块 NPZ。数组的第 2 维按查询 0 至 99 排列，记录分数、坐标、分类原值、空类概率和 B 组保留标记 |
| `results/full/predictions_*.jsonl.gz` | 每行一条检测记录，坐标为原图像素的左上角、宽、高 |
| `results/full/audit.json`、`metric_comparison.csv` | 验证结果、12 项 COCO 统计、论文与实验差值 |
| `results/full/curves_*.npz` | COCO 精确率、召回率、分数和 IoU 0.50 / 0.75 匹配。正数为标注 ID，0 为未命中，−1 为忽略，−2 为被过滤或未进入有效类别 |
| `results/full/sensitivity.csv`、`results/figures/` | 按分数下限重评的表和分析图 |

`verify.py` 检查 A 组复算与作者入口的 12 项统计（原始 0–1 单位，绝对容差 1e-10），核对图片与类别 ID、原始分块校验值、B 组逐条有序子集、匹配唯一性。自选的图像 139 与 181753 用于解释个例。版本或批量变化导致查询不同，请按实际输出重选示例。报告 AP 时将 COCOeval 的原始结果乘 100。

## 清理与来源

关闭项目的 Python 进程后，可移除项目内的 `.runtime-detr/`，其中有虚拟环境、上游代码、模型、压缩包、数据和缓存。保留 `results/` 以便复算，原始数据集和权重不随此代码分发。DETR 源码的许可证见[作者仓库](https://github.com/facebookresearch/detr/blob/29901c51d7fe8712168b8d0d64351170bc0f83e0/LICENSE)。COCO 图片按各自原始许可使用，参见 [COCO 使用说明](https://cocodataset.org/#termsofuse)。
