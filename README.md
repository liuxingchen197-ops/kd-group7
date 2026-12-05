# 基于知识蒸馏的轻量化图像分类方法研究

《新技术专题（1）》第 7 组。研究任务是从一张猫狗照片识别 37 个品种，量化小模型与教师的精度差距，以及应用蒸馏后能追回多少精度、节约多少推理开销。

## 快速运行 Demo

本地 CPU 即可运行，使用本项目训练好的权重。进入仓库根目录，在 Python 3.11 环境中安装依赖。

```powershell
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.4.6 Pillow==12.2.0
python demo.py
```

Windows 上装好依赖后，也可以双击 `run_demo.cmd` 启动。

在本机打开 [Demo](http://127.0.0.1:8765)。选择官方测试样本，可以比较两种蒸馏共同纠错、各自纠错、教师误判和输入变模糊后的结果。也可以上传本地图片，并把输入清晰度切换到 64 或 32 像素，比较教师、普通学生、仅输出蒸馏和双蒸馏的 Top-3。正式评估记录的是官方测试集表现，上传新照片属于现场演示。

## 实验设计

| 项目 | 设置 |
| --- | --- |
| 数据 | Oxford-IIIT Pet。训练 3,125、验证 555、官方测试 3,669，37 个类别 |
| 数据划分 | 从官方 trainval 中每类抽 15 张作验证，随机种子 20261204。核对样本编号和图像字节哈希跨集合无重复 |
| 输入 | RGB 中心裁剪/缩放至 144，再用 128×128。训练随机裁剪、翻转和亮度扰动，验证与测试中心裁剪 |
| 教师 | ImageNet-1K 预训练 ResNet-18，种子 71，微调 32 轮 |
| 学生 | ImageNet-1K 预训练 MobileNetV3-Small，所有实验各 28 轮 |
| 主对照及消融 | CE、仅输出蒸馏、仅注意力蒸馏、双蒸馏，分别使用 17、29、43 三个配对种子 |
| 参数分析 | 双蒸馏默认 T=4、α=0.6、β=1。种子 17 补做 T=2、T=8 和 α=0.3、α=0.9 单变量扫描 |
| 训练预算补充对照 | 用三个相同种子对普通训练、仅输出蒸馏、双蒸馏各从同一预训练初始化独立训练 56 轮。56 轮完整重排余弦曲线，教师仍用原固定权重 |
| 场景及误差 | 原始输入、64 像素与 32 像素降采样，按猫狗、品种混淆、教师答对与否分别分析 |
| 选模 | 仅看验证集 Top-1，若并列保留较早轮次。纯场景与降清晰度场景共用同一权重 |

训练使用 AdamW，骨干和分类层起始学习率分别为 0.0003 和 0.0015，权重衰减 0.01，前 2 轮热身后余弦退火。批大小为 48。配对学生使用相同训练顺序、增广随机数、预训练权重和分类头初始化。训练阶段冻结教师。测试阶段只加载最佳验证权重，FP32 评估。

输出蒸馏匹配加温后的类别概率，损失为 T² KL(p教师 ∥ p学生)。注意力蒸馏取教师 layer3 和学生 features[8] 的 8×8 特征，按通道均值求平方能量，将展平后的图作 L2 归一化，再计算平方差之和。整体损失为 (1−α) CE + α T² KL + β AT。推理时学生只运行原网络。

## 结果速查

28 轮官方测试 Top-1（3 个随机种子）中，普通学生为 74.93 ± 0.92%，仅输出蒸馏为 76.97 ± 0.42%，仅注意力蒸馏为 74.30 ± 0.11%，双蒸馏为 76.77 ± 0.19%。固定教师为 79.61%。双蒸馏相对普通训练增加 1.84 个百分点，仍落后教师 2.84 个百分点。教师和学生分别有 11,195,493 和 1,555,781 个参数。

本机 i7-14650HX 的 FP32 单线程推理中，教师和双蒸馏学生 P50 分别为 13.07 和 2.39 ms。每模型热身后计时 500 次，仅测前向。双蒸馏在 32 px 输入场景的平均 Top-1 为 37.76%，现场应结合图像质量和人工复核。

56 轮下，普通、仅输出和双蒸馏的 Top-1 分别为 73.81%、77.55%、77.69%。全部 26 次训练共 984 轮，累计约 53.1 分钟（含逐轮验证和检查点保存）。独立复算覆盖 78 组原始预测、1,500 条 CPU 延迟和 6 个扩展案例。

## 完整复现

推荐 RTX 4060 同等级或以上 GPU。训练和测试可用 CPU，耗时会显著增加。下面命令写入独立目录以便对比提交记录。

```powershell
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==2.4.6 Pillow==12.2.0 pyarrow==26.0.1
python fetch_pet.py
python pet_data.py --train data/pet-train.parquet --test data/pet-test.parquet --out data/cache
python train.py --device cuda --out results_repro
python evaluate.py --device cuda --out results_repro
python diagnose.py --results results_repro
python train.py --device cuda --out results_repro --long-budget
python budget.py --device cuda --out results_repro
python verify.py --results results_repro
```

若需重画图表，可另装 Matplotlib，再运行 `python plot_results.py --results results_repro`。绘图需要中文字体，Windows 可指定 `--font C:/Windows/Fonts/msyh.ttc`。

汇报中的八类示例照片、真实注意力图与消融差值图由 `python visual_diagnostics.py --cache data/cache --results results_repro` 生成。注意力图使用模型的中间层输出与实验损失相同的激活能量定义。

下载脚本固定镜像提交版本并核对 SHA-256。如果官方 Hugging Face 连接不稳，可以用 `python fetch_pet.py --mirror hf-mirror` 下载同一版本。数据缓存约 437 MiB，生成后可删除两个 Parquet 文件以回收约 754 MiB。首次训练会按 torchvision 权重定义下载 ImageNet 初始化权重。

## 审核证据

| 文件 | 用途 |
| --- | --- |
| `results/runs/*/history.csv` | 每轮训练准确率、验证准确率、损失分量和耗时 |
| `results/runs/*/config.json` 和 `fit.json` | 每次运行配置和验证集选模记录 |
| `results/runs/*/weights.pt` | 26 个验证集最佳检查点 |
| `results/predictions/*.npz` | 每个模型在三种输入场景的 3,669×37 原始 logits |
| `results/scores.csv`、`evaluation.json` | 每个模型的 Top-1、Top-5、Macro-F1、ECE 和混淆矩阵 |
| `results/latency.csv` | 教师与两种学生的 1,500 条单张 CPU 推理计时 |
| `results/teacher_conditioned.csv`、`class_recall.csv`、`confusion_pairs.csv` | 样本级和品种级误差分析 |
| `results/budget_comparison.csv`、`budget_evaluation.json` | 28／56 轮预算对照及各模型分场景的指标 |
| `results/extended_cases.json`、`results/examples` | 更多固定选择规则的蒸馏纠错与低清案例 |
| `results/split_indices.npz` | 原始训练集的训练、验证抽样索引及标签 |

可直接运行 `python verify.py` 从保存的 logits 和计时记录重新计算结果。样本级 bootstrap 使用种子 17 的同一对模型，在 3,669 张照片内部重采样 2,000 次。它只描述固定模型的图像抽样波动。三对种子的标准差衡量另一层训练波动。

### 资料与许可

1. Parkhi et al., *Cats and Dogs*, CVPR 2012。[Oxford-IIIT Pet 项目页](https://www.robots.ox.ac.uk/~vgg/data/pets/)
2. Hinton et al., *Distilling the Knowledge in a Neural Network*, 2015。[论文](https://arxiv.org/abs/1503.02531)
3. Zagoruyko & Komodakis, *Paying More Attention to Attention*, ICLR 2017。[论文](https://arxiv.org/abs/1612.03928)
4. He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016。[论文](https://arxiv.org/abs/1512.03385)
5. Howard et al., *Searching for MobileNetV3*, ICCV 2019。[论文](https://arxiv.org/abs/1905.02244)
6. 实验读取 [timm 数据镜像](https://huggingface.co/datasets/timm/oxford-iiit-pet) 的官方划分。示例图源自 Oxford-IIIT Pet，并做了 128×128 裁剪。上游镜像标示 CC BY-SA 4.0。[许可证](https://creativecommons.org/licenses/by-sa/4.0/)
