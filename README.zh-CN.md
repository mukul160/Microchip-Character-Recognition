# Task 7-2：非 CNN 字符分类（MLP）

ME5411 小组项目，Task 7-2。本文件夹是 Task 7 中**非 CNN** 那一半的自包含实现，并作为一个独立分支开发，因此不需要对 Tasks 1-6 或 Task 7-1 的 CNN 做任何破坏性修改。

**要真正运行它，请阅读 [`RUN_GUIDE.md`](RUN_GUIDE.md)。** 那份文件按顺序列出了每一条命令，以及每一步应当打印什么。

---

## 0. 最终结果（实测，非预测）

| 方法 | 官方测试准确率 | Macro F1 | Figure 1 |
|---|---|---|---|
| **主方法：MLP**（冻结配置） | **98.99%**（1760/1778） | **0.9899** | **10/10** |
| 可选：tuned HOG + RBF-SVM | 99.72%（1773/1778） | 0.9972 | 9/10 |
| 可选：fixed HOG + RBF-SVM | 99.61%（1771/1778） | 0.9961 | 未运行 |

这些数字的机器可读来源：

```text
results/experiments/pre_pad32_test.json                     MLP 官方测试
results/figures/pre_pad32_confusion_matrix.png              MLP 混淆矩阵
results/chip_inference/pre_pad32_chip_predictions.json      MLP 的 Figure 1
results/experiments/svm_hog32_tuned.json                    tuned SVM 官方测试
results/experiments/svm_hog32.json                          fixed SVM 官方测试
results/chip_inference/svm_hog32_tuned_chip_predictions.json  tuned SVM 的 Figure 1
results/selection_summary.csv                               9 个选型运行
results/final_summary.csv                                   仅冻结 MLP
```

冻结的 MLP 是 `models/pre_pad32_final.pt`。

两点观察，均按「实际测到的现象」陈述，而非普适定律：

* 在同分布的官方测试集上，**tuned HOG-SVM 得分更高**（99.72% 对 98.99%）；而在 10 个真实的 Task 6 分割字符上，**全部正确的反而是 MLP**（10/10 对 9/10）。因此排序在数据集域与芯片域之间并不延续，两者不能互相替代作为证据。
* tuned SVM 唯一的芯片错误是第 4 个字符（`4` 被预测为 `A`）。它保存的预处理使用 `resize=direct`，而 MLP 用 `aspect_pad`。该实验**并未**隔离这个变量，因此**不能**声称 direct resize 是原因。

可选的 SVM 是补充性基线，并且与 MLP 的两阶段「选型/定稿」协议**相互独立**：它用训练侧交叉验证调参，并直接报告官方测试结果。它不会被写入 `final_summary.csv`，那张表的语义始终是「冻结 MLP 在官方测试集上评估一次」。

---

## 1. 目的与范围

| 项目 | 值 |
|---|---|
| 任务 | 7-2，非 CNN 分类系统 |
| 方法 | 多层感知机（仅全连接，无卷积） |
| 可选项 | SVM 基线（`src/train_svm.py`），独立于 MLP，不是主路线 |
| 类别 | 7 类：`0 4 7 8 A D H` |
| 训练数据 | `dataset_2026`，共享 `split.csv` 中标记为 `train` 的行 |
| 测试数据 | `dataset_2026`，同一份 `split.csv` 中标记为 `test` 的行 |
| 输入约定 | `background = 0`、`character/foreground = 1`，适用于所有来源 |
| 选型信号 | 官方训练部分内部切出的验证子集（`val_accuracy`） |
| 官方测试集 | 只被 `src/evaluate.py` 读取一次，且只针对冻结的最终模型 |
| Figure 1 | **仅用于推理**——从不参与训练，从不用于选型 |

与本项目其他部分的关系：

* **Tasks 1-6** 分割芯片字符行。本文件夹仅在最终演示时*读取*它们的输出，不做重新分割，也不修改任何东西。
* **Task 7-1**（CNN 分支）拥有共享的训练/测试划分。本文件夹复用那份确切的 `split.csv`，从不自行生成划分，因此 Task 7-3 的对比是在完全相同的数据上进行的。
* **Task 7-3** 需要有效性与效率数字。两者都在此以机器可读的形式记录（准确率、混淆矩阵、逐类指标、参数个数、训练时间、以及在明确陈述条件下的推理时间）。

### 哪些是固定的、实际变动了什么、以及哪些没有探索

*由项目或随附材料固定：*七个类别、75%/25% 的划分比例、共享的 `split.csv`、非 CNN 的限制、Figure 1 仅用于推理、以及 Python 作为实现语言。

*由本实现的设计固定*（见第 6、7 节）：`background = 0` / `foreground = 1` 的输入约定、不存在 padding 设置、以及「先选型后定稿」的两阶段训练协议。

*在所报告的实验中真正变动过的*（9 次选型运行，见 `results/selection_summary.csv`）：输入分辨率（`32` vs `64`）、表示方式（灰度 vs 二值）、缩放模式（`direct` vs `aspect_pad`）、归一化（`unit` vs `zero_mean`）、隐藏层宽度与深度（`256`、`512`、`512-256`）、以及学习率（`1e-4`、`3e-3` 对比 `1e-3` 基线）。

*代码支持、但在所报告的实验中**并未**探索*——不要把下列内容说成已完成：无隐藏层的模型（`--hidden-sizes ""`；未完成的原因是空参数从 Windows PowerShell 传入很别扭）、dropout、权重衰减、以及批大小扫描。`RUN_GUIDE.md` 把它们保留为可选示例并标注为未执行。

*可作为配置使用、但不是项目要求：*激活函数、epoch 预算、随机种子、以及极性模式。

---

## 2. 预期的外部输入

代码中不内嵌任何隐藏的绝对路径。这三个输入以命令行开关传入，它们在本次检出中的真实位置是：

| 开关 | 它是什么 | 本仓库中的实际路径 |
|---|---|---|
| `--dataset-root` | 包含七个类别文件夹的文件夹 | `ME5411_Project-member-c-task7-cnn/ME5411_Project-member-c-task7-cnn/data` |
| `--split-file` | 共享的 Task 7 划分 | `ME5411_Project-member-c-task7-cnn/ME5411_Project-member-c-task7-cnn/data/splits/split.csv` |
| `--task6-dir` | Task 6 分割出的芯片字符 | `ME5411_Project-member-b-tasks-5-6/ME5411_Project-member-b-tasks-5-6/data/processed/task6` |

关于本次检出的两点说明，均已经过检查核实：

1. **数据集不在 `data/dataset_2026/` 之下。** 它直接位于 `.../data/` 下，即 `data/0/`、`data/4/`、`data/7/`、`data/8/`、`data/A/`、`data/D/`、`data/H/`。`resolve_dataset_root()` 接受两种布局，所以 `--dataset-root .../data` 现在就能用，而如果以后按文档所述方式解压 zip，`--dataset-root .../data/dataset_2026` 也能用。
2. **划分文件位于 Task 7-1 分支**，这是正确的：该分支是它的所有者。`split.csv` 内部的路径相对于那个分支根目录，加载器从那里解析它们。

`--task6-dir` 只有推理步骤需要。训练和评估从不读取它。

---

## 3. 创建环境（Anaconda，Python 3.10）

```bash
conda create -n me5411_task72 python=3.10
conda activate me5411_task72
pip install -r requirements.txt
```

`requirements.txt` 只列出代码实际导入的东西。scikit-learn 和 joblib **仅**为可选的 SVM 基线所需；MLP 流水线不导入它们。

PyTorch：`pip install torch` 会安装适合你平台的默认构建。如果你想要特定的 CUDA 构建，先从 <https://pytorch.org/get-started/locally/> 的选择器安装它，然后再运行 `pip install -r requirements.txt`。训练脚本在 CPU 上即可工作；GPU 是可选的，并会被自动检测（`--device auto`）。

可复现性限制，此说明是明示而非隐瞒：已为 Python、NumPy 和 PyTorch 设置固定随机种子，cuDNN 也被置于确定性模式，但某些 CUDA kernel 在多次运行之间仍非逐位一致。记录的耗时是结果 JSON 中所注明机器与设备上的挂钟时间。

---

## 4. 环境验证

```bash
python src/check_env.py
```

预期：Python 3.10.x，以及 numpy / Pillow / matplotlib / pandas / torch 的版本。它还会报告 CUDA 是否可用、以及可选的 scikit-learn 是否存在。如果任何必做导入缺失，它以非零码退出。

---

## 5. 数据与划分验证

```bash
python src/dataset.py \
  --dataset-root ../ME5411_Project-member-c-task7-cnn/ME5411_Project-member-c-task7-cnn/data \
  --split-file   ../ME5411_Project-member-c-task7-cnn/ME5411_Project-member-c-task7-cnn/data/splits/split.csv
```

它会检查并打印：七个类别、每个类别的图像计数、抽样得到的图像模式与尺寸、来自 `split.csv` 的每类别 train/test 计数、每个划分条目是否能解析到真实文件、是否有任何路径重复（train/test 泄漏）、以及每个路径中的文件夹是否与其 label 列一致。它以 `RESULT: verification OK` 或 `RESULT: verification FAILED` 加上具体问题结束。除非加上 `--audit`，否则不写出任何东西。

所提供的划分预期会报告 7112 张图像（每类 1016 张）以及每类 762 train / 254 test。

---

## 6. 唯一的输入约定

每一张进入模型的图像都要经过同一个预处理器，它把所有来源统一到**唯一**一套约定：

```text
background = 0        character / foreground = 1
```

这是四件过去可能各自漂移的事情的唯一真源。它们现在被一起定义，并由审计代码检查：

| 项目 | 规则 |
|---|---|
| 极性 | `auto_dark_bg` 会反转“边框偏亮”的那一类来源。也就是数据集图像（浅底深字），但**不包括** Task 6 裁剪图（黑底亮字）。 |
| 前景/背景数值 | 背景 `0`，前景 `1` |
| 二值表示 | 经过极性步骤后字形是亮的部分，因此二值化是 `pixel > threshold`，得到的同样是前景 `1`、背景 `0` |
| padding | `aspect_pad` 用背景值 `0` 填充，这是**由构造保证**的。这里刻意不提供 `pad_value` 选项：正是「第二套独立约定」让 padding 曾经与极性相矛盾。 |

归一化（`unit`、`zero_mean`）在 padding **之后**应用，因此 `0` 始终指 [0, 1] 强度尺度。

`src/dataset.py --audit` 是**测量**这一点而不是口头断言：审计记录里有一个 `convention_check` 块，它测量每一类以及每一张 Task 6 裁剪图在预处理后的边框水平，并报告 `passed: true/false`。审计图会把原始图像与预处理后的图像并排显示，所以极性回归是**可见的**，而不只是文字上的。

## 7. 训练：两个不得混淆的阶段

Task 7-2 分为选型阶段与定稿阶段。官方 25% 测试集只被**触碰一次**，由冻结的最终模型触碰。

```text
official 75% training portion
        |
        +-- 90% fit  +  10% validation      <- selection stage
        |       用于：预处理、架构、超参数、以及 E*
        |
        +-- all 100%                        <- final stage
                从零重训恰好 E* 个 epoch
                        |
                        v
                official 25% test set       <- 由 src/evaluate.py 评估一次
                        |
                        v
                Figure 1 inference          <- src/infer_chip.py
```

### 7.1 选型阶段（默认）

```bash
python src/train.py \
  --split-file   ../ME5411_Project-member-c-task7-cnn/ME5411_Project-member-c-task7-cnn/data/splits/split.csv \
  --dataset-root ../ME5411_Project-member-c-task7-cnn/ME5411_Project-member-c-task7-cnn/data \
  --exp-name baseline_gray32 \
  --input-size 32 --representation gray --resize direct \
  --hidden-sizes 256 --epochs 20 --batch-size 128 --learning-rate 1e-3 \
  --val-fraction 0.1 --seed 42
```

输出：

| 路径 | 内容 |
|---|---|
| `models/<exp-name>.pt` | 选型阶段 checkpoint（验证最优 epoch） |
| `results/experiments/<exp-name>.json` | 配置、历史、验证指标、耗时 |
| `results/experiments/<exp-name>_history.json` | 仅逐 epoch 历史 |

`train.py` 完全不读取测试图像：它只从划分里报告测试行的**数量**，不会把数据集实例化出来。

主要选型指标是 **`val_accuracy`**。`val_loss` 会被记录，用于诊断收敛与过拟合，但不作为第一排序依据。参数个数、训练时间与每 epoch 时间也记录在同一份记录里，以便讨论「准确率 versus 效率」的权衡，但它们不会悄悄取代准确率。

### 7.2 用验证指标比较各配置

```bash
python src/collect_results.py --results-dir results --stage selection
```

写出 `results/selection_summary.csv` 与 `results/figures/selection_summary.png`。**这张表刻意不含测试准确率**：按测试准确率给配置排名会破坏最终评估的独立性。

### 7.3 定稿阶段：在完整官方 75% 上重训

```bash
python src/train.py \
  --split-file   ../ME5411_Project-member-c-task7-cnn/ME5411_Project-member-c-task7-cnn/data/splits/split.csv \
  --dataset-root ../ME5411_Project-member-c-task7-cnn/ME5411_Project-member-c-task7-cnn/data \
  --exp-name pre_pad32 \
  --stage final --retrain-from results/experiments/pre_pad32.json \
  --input-size 32 --representation gray --resize aspect_pad \
  --hidden-sizes 256 --batch-size 128 --learning-rate 1e-3
```

这就是实际产出所报告结果的那条命令：`--exp-name pre_pad32` 搭配
`--resize aspect_pad`，`E* = 20` 从 `results/experiments/pre_pad32.json` 读取。
换成别的 `<exp-name>` 就是用你自己的名字跑同一套流程。

`E*` 是从选型记录里**读取**的，不是重新手打的：手打的 epoch 数一旦与记录不一致，就会悄悄破坏协议。模型会被**重新初始化**，在全部 5334 个训练样本上训练恰好 `E*` 个 epoch，没有验证子集，也没有早停。

| 路径 | 内容 |
|---|---|
| `models/<exp-name>_final.pt` | 最终 checkpoint——唯一应当被评估的那一个 |
| `results/experiments/<exp-name>_final.json` | 定稿阶段记录 |

两个 checkpoint 都带有 `stage` 与 `checkpoint_role` 字段，因此不会被混淆。

## 8. 评估（一次，针对冻结的最终模型）

本仓库中冻结的最终 MLP 是 **`models/pre_pad32_final.pt`**，它正是由上面 7.3 的命令配合下面这条评估命令产出的：

```bash
python src/evaluate.py \
  --checkpoint   models/pre_pad32_final.pt \
  --split-file   ../ME5411_Project-member-c-task7-cnn/ME5411_Project-member-c-task7-cnn/data/splits/split.csv \
  --dataset-root ../ME5411_Project-member-c-task7-cnn/ME5411_Project-member-c-task7-cnn/data
```

`evaluate.py` **会拒绝**给选型阶段的 checkpoint 打分，因为那会把测试集拖进选型循环。`--allow-selection-stage` 仅供冒烟测试，并会把记录标记为不可报告。

只评估 `test` 行，并写出：

* `results/experiments/<exp-name>_test.json` —— 准确率、macro F1、逐类 precision/recall/F1、混淆矩阵、最大的混淆项、参数个数、带有时序条件的批处理与单样本推理计时、设备与环境。
* `results/experiments/<exp-name>_test_predictions.csv` —— 逐样本预测。
* `results/figures/<exp-name>_confusion_matrix.png`、`..._training_curves.png`、`..._test_errors.png`。

指标定义位于 `src/metrics.py`，MLP 和可选的 SVM 基线都会导入它，因此两种方法以完全相同的方式评分。

### 8.1 汇总表

```bash
python src/collect_results.py --results-dir results --stage selection
python src/collect_results.py --results-dir results --stage final
```

分别写出 `results/selection_summary.csv`（9 个选型运行）与 `results/final_summary.csv`（冻结 MLP 的官方测试结果），各配一张图。两个文件刻意分开，因此永远不会被读成同一个排名。可选的 SVM 基线只在控制台以独立区块打印，且刻意不写入任何一张 CSV。

## 9. Figure 1 推理

前提：Task 6 的输出必须存在（`index.csv`、`char_01_binary.png` … `char_10_binary.png`，以及 `*_gray_foreground.png` 版本）。请先运行 Tasks 1-6；本文件夹从不重新生成分割。

```bash
python src/infer_chip.py \
  --checkpoint models/pre_pad32_final.pt \
  --task6-dir  ../ME5411_Project-member-b-tasks-5-6/ME5411_Project-member-b-tasks-5-6/data/processed/task6 \
  --crop-kind binary
```

这条命令产出了所报告的 10/10 结果。

它精确复现 checkpoint 的预处理，按 Task 6 的顺序对每个字符预测一个类别，打印逐字符表格和拼接后的字符串，并写出 `results/chip_inference/<exp-name>_chip_predictions.{json,csv}` 以及 `results/figures/<exp-name>_chip_predictions.png`。如果 Task 6 的文件缺失，它会以一条解释性信息停下。

**Figure 1 仅用于推理，且在模型冻结之后才运行。** 已知的芯片文本只在预测产生之后才被比较，且仅用于报告。预测字符串与已知文本不同是正常结果——它是关于域差的证据，不是回头修改模型的信号。

## 10. Notebook

```bash
jupyter notebook
```

然后打开 `notebooks/task7_2_analysis.ipynb`。设置第一个单元格中的三个路径，并从上到下运行。notebook 中不含任何核心逻辑：它导入 `src/` 并读取上述脚本写出的 JSON 记录，因此它只能显示实测结果。如果某一步尚未运行，notebook 会如实说明，而不是显示占位内容。

## 11. 可选的 SVM 基线

与 MLP 完全分离，而且**不是** Task 7-2 的主路线。跳过它 Task 7-2 依然是完整的。只在 MLP 流水线完成之后再动它。

```bash
python src/train_svm.py \
  --split-file   ../ME5411_Project-member-c-task7-cnn/ME5411_Project-member-c-task7-cnn/data/splits/split.csv \
  --dataset-root ../ME5411_Project-member-c-task7-cnn/ME5411_Project-member-c-task7-cnn/data \
  --exp-name svm_hog32 --feature-source hog --input-size 32 --kernel rbf --C 10
```

特征是原始像素、自实现 HOG、或两者（`src/features.py`）。scaler 仅在训练一侧拟合。`--tune` **仅在训练一侧**运行交叉验证网格搜索。结果写入 `results/experiments/svm_hog32.json`，采用与 MLP 相同的指标定义。它的 Figure 1 推理是 `src/infer_chip_svm.py`。

## 12. 复现顺序

顺序很重要：任何用于选择配置的步骤都不能排在测试集被读取之后。

1. 创建并激活 conda 环境（第 3 节）。
2. `pip install -r requirements.txt`。
3. `python src/check_env.py`（第 4 节）。
4. `python src/dataset.py ... --audit --task6-dir <task6>`，用于验证数据、检查审计里的 `convention_check` 块、并生成审计图（第 5-6 节）。
5. 选型阶段：训练基线以及每一个受控的预处理/架构/超参数变体（第 7.1 节及 `RUN_GUIDE.md`）。
6. `python src/collect_results.py --results-dir results --stage selection`，从**验证**指标中选择配置与 `E*`（第 7.2 节）。
7. 冻结配置，然后把它在完整官方 75% 上重训恰好 `E*` 个 epoch（第 7.3 节）。
8. 对最终 checkpoint 运行 `python src/evaluate.py ...`——唯一一次官方测试评估（第 8 节）。
9. 确认 Tasks 1-6 的输出已存在，然后运行 `python src/infer_chip.py ...`（第 9 节）。
10. 可选：对 Figure 1 上 `direct` 与 `aspect_pad` 的差异做 post-hoc 分析，并明确标注它没有影响选型（第 9 节）。
11. 可选：`python src/train_svm.py ...` 和 `python src/infer_chip_svm.py ...`（第 11 节）。
12. 打开 `notebooks/task7_2_analysis.ipynb` 并运行，以获取报告表格与图（第 10 节）。

## 13. 给报告的诚实性说明

* 本仓库中没有任何准确率、耗时或混淆矩阵数值是手工写入的。`results/` 中的每一个数字都由运行代码产生；这些文件夹交付时故意不含结果。
* 预处理、架构与超参数都是使用官方训练部分内部的验证指标来选择的。官方测试集与 Figure 1 按设计被排除在该循环之外，而 `evaluate.py` 除非被显式覆盖，否则会拒绝给非最终 checkpoint 打分。
* 指标由 `src/metrics.py` 计算，MLP 和 SVM 都导入它，因此两种方法以完全相同的方式评分。
* MLP 的参数个数与 SVM 的支持向量个数是不同单位。SVM 记录报告 `estimated_stored_floats` 作为可比较的规模数字，并明确说明了这一点。
* 在不同设备或不同批大小上测得的耗时不可直接比较；每个计时块都记录其设备、批大小和预热流程。
* `direct` 缩放会扭曲 Task 6 裁剪图的宽高比，而 `aspect_pad` 模式不会。在数据集上两种模式完全相同，因为数据集图像本来就是正方形；哪一种在 Figure 1 上迁移得更好，是作为关于域差的 post-hoc 观察来报告，从不用于挑选最终模型。
