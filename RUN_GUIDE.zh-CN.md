# Task 7-2 运行指南：确切命令与预期输出

在 conda 环境中按顺序手动执行 Task 7-2 所需的一切。每一步给出命令、它写出什么，以及一次**正确**的运行看起来是什么样。

贯穿全文的两条基本规则：

* **「预期输出」代码块中的数字，要么是我通过检查随附文件核实过的结构性事实（计数、尺寸、类别名），要么是程序关于自身打印出来的信息。** 这里没有任何准确率、损失或耗时数值被当作预期值引用，因为它们取决于你的机器和这次运行。凡是无法事先知道的值，都写成 `<...>`。
* **Figure 1 仅用于推理。** 第 1-8 步中没有任何内容在微芯片图像上训练，也没有用它的已知文本去选择任何东西。

### 哪些是真正执行过的，哪些只是示例

所报告的实验都已经真实运行，结果位于 `results/`。贯穿第 4、5、8-9 节的示例是 **`pre_pad32`**，它也正是实际被冻结并报告的那套配置：

```text
frozen final MLP : models/pre_pad32_final.pt
official test    : 98.99% (1760/1778), macro F1 0.9899
Figure 1         : 10/10
```

所以当本指南写出 `pre_pad32_final.pt` 时，该文件是**真实存在**的，并且就是最终模型。把同样的命令换成别的 `--exp-name`，就是用你自己的名字把同一套流程跑一遍。

第 7 节标出了三组「代码支持、但在所报告的实验中**并未执行**」的实验。它们作为可选示例保留，并已如此标注——不要把它们读成已完成的结果。

---

## 0. 开始之前

### 0.1 用哪个 shell，从哪个目录运行

下面所有命令都**从本文件夹**运行，即包含本文件和 `src/` 的那个文件夹：

```text
.../ME5411_Project-member-d-task7-2/ME5411_Project-task7-2/
```

路径都是相对于该文件夹书写的。在 Windows 上，已激活的 conda 环境在 PowerShell 和 `cmd` 中都能工作；在 macOS/Linux 上任何 shell 都可以。续行符用 `\` 表示（bash/macOS/Linux）。**在 PowerShell 中，把行尾的 `\` 换成反引号 `` ` ``，或者干脆把整条命令写成一行。** `"..."` 引号在两者中相同。

### 0.2 三个外部输入

设置一次并重复使用。它们指向本次检出中的另外两个分支。

```bash
DATA=../ME5411_Project-member-c-task7-cnn/ME5411_Project-member-c-task7-cnn/data
SPLIT=../ME5411_Project-member-c-task7-cnn/ME5411_Project-member-c-task7-cnn/data/splits/split.csv
TASK6=../ME5411_Project-member-b-tasks-5-6/ME5411_Project-member-b-tasks-5-6/data/processed/task6
```

| 变量 | 其中必须包含什么 |
|---|---|
| `DATA` | 七个类别文件夹 `0/ 4/ 7/ 8/ A/ D/ H/` |
| `SPLIT` | 共享的 Task 7-1 `split.csv`（**不要自己另建一份**） |
| `TASK6` | Task 6 的输出：`index.csv` + `char_01_binary.png` … `char_10_binary.png` |

继续之前先用眼睛确认：

```bash
ls "$DATA"        # expect: 0  4  7  8  A  D  H   (and possibly other files)
ls "$SPLIT"       # expect the file to exist
ls "$TASK6"       # expect index.csv and char_01..char_10 files
```

如果没有 `ls`（纯 `cmd`），就用 `dir "$DATA"` 等。

### 0.3 我关于随附数据核实到的事实（这样你可以信任这些界面）

| 事实 | 值 | 如何核实的 |
|---|---|---|
| 每个类别的图像数 | 1016 | 数了文件清单 |
| 图像总数 | 7112 | 同一份清单 |
| `split.csv` 数据行数 | 7112 | 行数统计（含表头为 7113） |
| 每类别 train / test | 762 / 254 | `make_split.py` 中的 `round(1016 * 0.75)`，加上 `split.csv` 的表头行计数 |
| 图像尺寸 | 128x128 | 打开了若干类别的代表性图像 |
| 数据集图像（存储态） | **浅色**背景，**深色**字符 | 查看了 `data/0/img001-00002.png` |
| Task 6 裁剪图（产出态） | **黑色**背景，**白色**字符 | 查看了 `data/processed/task6/char_01_binary.png` |
| Task 6 裁剪尺寸 | 非正方形、紧致裁剪、8 px 填充 | 读取了 `task6/index.csv` 和 `metadata.json`，例如 H 是 104x134 |

你会在输出中看到两个后果，代码是显式处理它们的，而不是把它们藏起来：

1. 数据集**不在** `data/dataset_2026/` 子文件夹里。它直接在 `data/` 下。因此照原样写 `--dataset-root "$DATA"` 是正确的。
2. 两个来源在**存储时**极性相反。流水线会把它归约到唯一一套约定（见下一节），而不是把它留成一个隐含假设。

### 0.4 唯一的输入约定（background = 0，foreground = 1）

每一张进入模型的图像最终都是**深色背景、亮色字符**：

```text
background = 0            character / foreground = 1
```

| 项目 | 本项目中的规则 |
|---|---|
| 极性 | `--polarity auto_dark_bg`（默认）会反转“边框环偏亮”的那一类来源。也就是数据集图像（浅底深字），但**不包括** Task 6 裁剪图（黑底亮字）。 |
| padding | `--resize aspect_pad` 用背景值 `0` 填充。这里没有可以设错的 padding 选项。 |
| 二值 | `--representation binary` 加阈值后得到前景 `1`、背景 `0`，与灰度路径是同一套约定。 |
| 归一化 | 在 padding 之后应用，因此 `0` 始终指 [0, 1] 尺度 |

第 3 步的审计会**测量**这一点，而不是口头断言，并打印一行 `convention check: PASS/FAIL`。如果那一行显示 FAIL，请停下来并报告——它意味着流水线不再产出本指南所描述的约定。

---

## 1. 创建环境

```bash
conda create -n me5411_task72 python=3.10
conda activate me5411_task72
pip install -r requirements.txt
```

**预期：** conda 解析并创建环境；pip 安装 `numpy Pillow matplotlib pandas torch jupyter ipykernel scikit-learn`。`scikit-learn` 只用于第 10 步的可选 SVM 基线——如果它装不上，就把那一行从 `requirements.txt` 中删掉，所有必做步骤仍然可以工作。

### 1.1 检查环境

```bash
python src/check_env.py
```

**预期输出形状：**

```text
========================================================================
Task 7-2 environment check
========================================================================
python           : 3.10.x
executable       : <...>/envs/me5411_task72/bin/python
platform         : ...
project root     : <...>/ME5411_Project-task7-2

mandatory packages
  numpy         : 1.2x.x
  PIL           : 1x.x.x
  matplotlib    : 3.x.x
  pandas        : 1.x.x / 2.x.x
  torch         : 2.x.x

optional packages (only the SVM baseline / notebook need these)
  sklearn       : 1.x.x
  joblib        : 1.x.x
  IPython       : ...
  nbformat      : ...

torch / CUDA     : torch 2.x.x, CUDA available: True/False ...
project modules
  dataset, features, labels, metrics, model, task6 : OK
  class order                                     : ['0', '4', '7', '8', 'A', 'D', 'H']

RESULT: OK - the mandatory environment is ready.
```

`RESULT: OK` 意味着所有必做导入都工作，包括本项目自己的模块。如果它显示 `FAILED`，先修好它再继续——不要往下跳。

---

## 2. 验证数据集与共享划分

```bash
python src/dataset.py --dataset-root "$DATA" --split-file "$SPLIT"
```

**预期输出形状：**

```text
========================================================================
DATASET
========================================================================
root            : <...>/data
classes         : 0, 4, 7, 8, A, D, H
  class 0       : 1016 images
  class 4       : 1016 images
  class 7       : 1016 images
  class 8       : 1016 images
  class A       : 1016 images
  class D       : 1016 images
  class H       : 1016 images
total           : 7112 images
modes sampled   : {'L': <n>}          <- grayscale
sizes sampled   : {'128x128': <n>}
images sampled  : <n, about 200>

========================================================================
SHARED SPLIT
========================================================================
file            : <...>/split.csv
rows            : 7112
 class   train    test
     0     762     254
     4     762     254
     7     762     254
     8     762     254
     A     762     254
     D     762     254
     H     762     254
 total    5334    1778
train fraction  : 0.7500

RESULT: verification OK - dataset and shared split are usable
```

**怎么读这个。** `verification OK` 意味着：七个类别都在，每个类别在划分中都出现，没有重复路径（因此没有因重复而造成的 train/test 泄漏），列出的每个文件都能在磁盘上解析到，并且每个路径的文件夹名与其 `label` 列一致。其中任何一项失败都会打印 `PROBLEM: ...` 以及 `RESULT: verification FAILED`，并返回非零退出码。

**如果 `modes sampled` 显示的除了单一灰度模式之外还有别的**，或者 `sizes sampled` 显示多于一种尺寸，运行仍会继续，但会打印 `WARNING`。那种情况下请告诉我：它会改变预处理的讨论方向。

## 3. 数据审计与域差检查

```bash
python src/dataset.py --dataset-root "$DATA" --split-file "$SPLIT" \
  --audit --task6-dir "$TASK6" --output-dir results
```

**写出：**

```text
results/audit_dataset.json             counts, sizes, modes, per-class intensity stats
results/audit_task6.json               Task 6 crop geometry and polarity
results/figures/audit_classes.png      6 training samples per class
results/figures/audit_task6.png        the 10 Task 6 crops, normal and inverted
```

**预期额外输出：** 与第 2 步相同的 dataset/split 块，外加一个 Task 6 块：

```text
========================================================================
TASK 6 CROPS (inference only)
========================================================================
directory       : <...>/task6
characters      : 10
aspect range    : [<min>, <max>]        <- values below 1.0 mean wider than tall
  # 1 ref H  104x134 aspect 0.776  black (white foreground)
  # 2 ref D  ...
  ...
  #10 ref 0  ...
```

这十个 `ref` 字符按顺序应当读作 `H D 4 4 7 8 0 A 0 0`。它们来自 Task 6，是**人工参考标签，不是预测结果**。

**打开那两张 PNG 看一看。** `audit_task6.png` 直接展示了极性差异：上面一行是 Task 6 裁剪图（黑底白字符），下面一行是同一张裁剪图取反后的样子（浅底深色字符），也就是数据集看起来的样子。

**一个在训练任何东西之前快速检查预处理的完整示例。** 用这两张图，加上从项目文件夹执行的这一行命令，确认默认的极性处理确实对齐了两个域：

```bash
python -c "import sys; sys.path.insert(0,'src'); import dataset as ds; from pathlib import Path; cfg=ds.PreprocessConfig(input_size=32,resize='direct',representation='gray'); p=ds.build_preprocessor(cfg); import numpy as np; d=ds.load_gray(Path('$DATA')/'0/img001-00002.png'); c=ds.load_gray(Path('$TASK6')/'char_01_binary.png'); print('dataset raw: border median', round(float(np.median(np.r_[d[0],d[-1],d[:,0],d[:,-1]])),3), '-> after preprocess: corner', round(float(p(d)[0,0]),3)); print('task6   raw: border median', round(float(np.median(np.r_[c[0],c[-1],c[:,0],c[:,-1]])),3), '-> after preprocess: corner', round(float(p(c)[0,0]),3))"
```

**预期：** 对数据集图像，原始边框中位数接近 **1**（存储态是浅色背景），因此极性步骤会把它反转，预处理后的边框接近 **0**。对 Task 6 裁剪图，原始边框中位数接近 **0**（产出态是黑色背景），因此它被保持不变，预处理后的边框也接近 **0**。两个来源因此都进入唯一约定——深色背景、亮色字符——这正是第 3 步里 `convention check: PASS` 所断言的内容。如果某个「预处理后边框」反而接近 1，请停下来并报告：约定的应用出了问题。

---

## 4. 选型阶段：基线训练

这是两阶段中的第 1 阶段。它在官方 75% 训练部分内部切出的 fit/validation 划分上训练。**这里没有任何东西读取官方测试集**，而且这是被强制保证的：`train.py` 连测试图像都不会实例化。

```bash
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name pre_pad32 \
  --stage selection \
  --input-size 32 --representation gray --resize direct --normalization unit \
  --hidden-sizes 256 --activation relu --dropout 0.0 \
  --epochs 20 --batch-size 128 --learning-rate 1e-3 --weight-decay 0.0 \
  --val-fraction 0.1 --seed 42 --device auto
```

**这里的每个开关都是实现默认值，不是项目要求。** 第 6-7 节会有意改动它们。

**关于本指南用作示例的名字。** `--exp-name` 只是一个自由标签，不必与开关一致。在所报告的实验中，32x32 下 `direct` 缩放的那次运行叫 `baseline_gray32`，而 `aspect_pad` 的那次叫 `pre_pad32`——这就是为什么第 6 节 A3 会拿这两个名字作对比。上面的命令为了与第 5、8 节保持连贯而沿用 `pre_pad32`，所以如果你照字面执行，你的选型阶段 checkpoint 会是一次 `direct` 缩放的运行、却存在这个名字下。要精确复现所报告的 checkpoint，请用 `--exp-name baseline_gray32 --resize direct` 与 `--exp-name pre_pad32 --resize aspect_pad`。

**写出：**

| 路径 | 内容 |
|---|---|
| `models/pre_pad32.pt` | 选型阶段 checkpoint（验证最优 epoch） |
| `results/experiments/pre_pad32.json` | 配置、历史、验证指标、耗时 |
| `results/experiments/pre_pad32_history.json` | 每个 epoch 的历史 |

**预期输出形状：**

```text
========================================================================
Task 7-2 MLP training: pre_pad32  [stage: selection]
========================================================================
device           : cuda / cpu
preprocessing    : {'input_size': 32, 'resize': 'direct', 'representation': 'gray',
                    'threshold': None, 'threshold_source': 'none',
                    'polarity': 'auto_dark_bg', 'normalization': 'unit'}
architecture     : 1024 -> 256 -> 7 (relu)
epochs           : 20  (search budget; select the best epoch on validation)
dataset root     : <...>/data
split root       : <...>/ME5411_Project-member-c-task7-cnn
train rows       : 5334 (fitting on 4800, validating on 534)
test rows        : 1778 in the shared split (not loaded here; only src/evaluate.py reads the test set)
parameters       : 264,199
epoch   1/20  train loss <...> acc <...>  val loss <...> acc <...>  <t>s
...
epoch  20/20  train loss <...> acc <...>  val loss <...> acc <...>  <t>s

training finished: <t>s total, best epoch <n> (val_accuracy=<v>)
selection stage: checkpoint holds the best-validation epoch (E* = <n>). Selection used validation only; the official test set was not read.
checkpoint       : <...>/models/pre_pad32.pt
experiment record: <...>/results/experiments/pre_pad32.json
history record   : <...>/results/experiments/pre_pad32_history.json

This is a SELECTION-stage checkpoint. Compare configurations by val_accuracy ...
```

**在信任任何下游结果之前要做的检查：**

1. `test rows : 1778 in the shared split (not loaded here ...)`。注意这个措辞：脚本只从划分里报告数量，**不会**加载图像。`train rows : 5334` 减去验证留出部分，等于「fitting on」的数字（4800 + 534 = 5334）。
2. `parameters : 264199`（基线架构），你可以自己核算：隐藏层 `1024*256 + 256 = 262,400`，输出层 `256*7 + 7 = 1,799`，合计 **264,199**。如果你打印出的计数不同，就去看横幅里的 `architecture : ...` 那一行——那一行说明了真实形状，而打印出的参数计数始终是实际构建内容的权威依据。只有横幅形状与计数之间不一致才说明有问题。
3. 损失应当在 20 个 epoch 内**下降**，验证准确率不应崩塌。如果训练准确率上升而验证准确率下降，那就是过拟合——这是第 7 节的正当发现，不是 bug。
4. 打印出的 `preprocessing` 块必须显示 `'polarity': 'auto_dark_bg'`，并且**不得**包含 `pad_value` 键。它们的出现或缺失，就是确认约定清理已生效的方式。

**耗时说明。** 总训练时间主要由你的硬件决定。在现代 GPU 上，这个基线远不到一分钟；在 CPU 上预计几分钟。这两个数我都没有测过，所以请把你自己的数字当作测量结果。

**为选型记录的内容。** 每条记录都带有 `val_accuracy`、`best_selection_metric`、`final_epoch_val_loss`、`best_epoch`、`parameter_count`、`timings.training_total_seconds` 与 `timings.steady_state_seconds_per_epoch`。主要排序依据是 `val_accuracy`；`val_loss` 用于诊断收敛与过拟合；参数个数与耗时用于「准确率 versus 效率」的讨论。它们中没有一个是官方测试集。

## 5. 比较各配置（仅用验证指标——不要用测试集）

在跑完第 6、7 节的实验之后，把它们收集起来：

```bash
python src/collect_results.py --results-dir results --stage selection
```

**写出** `results/selection_summary.csv` 与 `results/figures/selection_summary.png`，并打印：

```text
====================================================================================================
SELECTION STAGE - compare configurations by validation metrics only
====================================================================================================
experiment               res repr    hidden      val_acc   E*  val_loss    params  train_s
<best first>             ...  ...     ...          0.<...>  ...  0.<...>    <...>     <...>
...
```

图中的右侧面板把 `val_accuracy` 对参数个数画出，这就是报告在比较例如 32x32 与 128x128 时所需要的「准确率/效率」证据。

**这张表刻意不含测试准确率。** 用测试准确率给配置排名，恰恰会让最终测试数字不再是独立估计。如果你想要某个配置的测试数字，那个配置必须成为冻结的最终配置（第 8 节）。

**怎么选。** 选 `val_accuracy` 最好的配置。同时看它旁边的 `val_loss`，确认这次运行是收敛的而不是震荡的。然后再考虑参数个数与训练时间——一个分辨率如果只换来可忽略的验证增益、却带来大幅参数增加，那是一个值得讨论的权衡，而不是自动的胜出。记录 `E*`，即所选配置的最优 epoch。

## 6. 实验集 A——预处理（任务要求）

这些实验是**受控的**：相对于基线一次只改一个因素。每条命令就是基线命令改一处。

**不要对它们运行 `evaluate.py`。** 每个变体都在选型阶段运行，然后用 `collect_results.py --stage selection` 比较（第 5 节）。对每个变体都跑 `evaluate.py` 会让官方测试集成为选型的一部分，而且 `evaluate.py` 本来也会拒绝给选型阶段 checkpoint 打分，除非你显式覆盖。

### A1. 输入分辨率：用 64 而不是 32

```bash
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name pre_res64 --stage selection \
  --input-size 64 --representation gray --resize direct \
  --hidden-sizes 256 --epochs 20 --batch-size 128 --learning-rate 1e-3
```

为什么这重要：64x64 意味着 4096 个输入特征而不是 1024 个，所以仅第一层就有 4 倍的参数。对 MLP 而言，分辨率是有效性对效率最清晰的一个旋钮，这正是作业把缩放/填充列为预处理主题的原因。在选型表里同时比较 `val_accuracy` **和** `parameters`。

### A2. 灰度 vs 二值

```bash
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name pre_bin32 --stage selection \
  --input-size 32 --representation binary --threshold-from-train --resize direct \
  --hidden-sizes 256 --epochs 20 --batch-size 128 --learning-rate 1e-3
```

`--threshold-from-train` 用 Otsu 方法在**仅训练图像**上导出阈值，打印出的 `preprocessing` 块会显示 `'threshold_source': 'dataset_train_otsu'` 以及该数值。没有任何假设：如果你想看对该阈值的敏感性，就用一个显式不同的值跑第二个二值实验，例如 `--threshold 0.5`（此时它会报告 `'threshold_source': 'provided'`）。两个变体都是诚实的实验；区别只在于该值是导出的还是选定的。

注意这套约定：二值化之后字形是 `1`、背景是 `0`，与灰度路径相同，因此两种表示方式的差别只在于保留了多少强度信息。

### A3. 直接缩放 vs 保持宽高比缩放 + 填充

在**数据集**上，这个因素按构造就与基线完全相同：数据集图像本来就是正方形的，所以 `aspect_pad` 在那里不会产生任何填充。它的效果只出现在非正方形的 Task 6 裁剪图上。

```bash
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name pre_pad32 --stage selection \
  --input-size 32 --representation gray --resize aspect_pad \
  --hidden-sizes 256 --epochs 20 --batch-size 128 --learning-rate 1e-3
```

**预期：** `pre_pad32`（`aspect_pad`）与 `baseline_gray32`（`direct`）的 `val_accuracy` 应当相同（或只在最后几位上不同），因为填充路径在正方形输入上从未被触发。在所报告的实验中，两者都得到 0.992481 的验证准确率与完全相同的验证损失，这正是为什么二者之间的取舍必须依据 Task 6 裁剪图的几何形状来论证，而不是依据数据集一侧的准确率差异。如果你的两次运行差别很大，那就是缩放模式之外还有别的东西变了——重新检查命令。

由于数据集一侧的对比在这里不具信息量，真正有意思的对比在 Figure 1 上——而那个对比是**在所有最终评估之后运行的 post-hoc 分析**（第 9 节）。它绝不能用来挑选缩放模式。请依据数据集一侧的验证证据在 `direct` 与 `aspect_pad` 之间做选择，并把 Figure 1 上的差异作为域差观察来报告。

### A4. 归一化

```bash
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name pre_zm32 --stage selection \
  --input-size 32 --representation gray --resize direct \
  --normalization zero_mean \
  --hidden-sizes 256 --epochs 20 --batch-size 128 --learning-rate 1e-3
```

`zero_mean` 是固定的、有文档记载的映射 `x -> 2x - 1`（范围 [0,1] -> [-1,1]）。它故意**不是**逐图像均值/标准差标准化，因为逐图像统计量在数据集和芯片裁剪图之间会不同，从而把这种差异泄漏进特征里。

---

## 7. 实验集 B——架构与超参数

同样一次一个因素，全部在同一个划分上，全部在**选型**阶段。每条命令都带 `--stage selection`。

**其中哪些在所报告的实验中真正执行过：**

| 组 | 是否执行 |
|---|---|
| B1 宽度/深度 `arch_w512`、`arch_512_256` | **是**——在 `results/selection_summary.csv` 中 |
| B1 `arch_linear`（无隐藏层） | **否**——未执行。在 Windows PowerShell 下传空的 `--hidden-sizes ""` 很别扭，所以这一项从未完成 |
| B3 学习率 `lr_1e-4`、`lr_3e-3` | **是**——在 `results/selection_summary.csv` 中 |
| B2 dropout / 权重衰减 | **否**——未执行 |
| B4 批大小 | **否**——未执行 |

这三组未执行的实验作为**可选示例**保留在下面，以便有人想继续这项研究时命令可用。它们不是已完成的结果，不得如此呈现。

### B1. 深度与宽度

下面 `arch_w512` 与 `arch_512_256` 是跑过的两项；`arch_linear` 是未完成的**可选示例**。

```bash
# OPTIONAL EXAMPLE - NOT EXECUTED: no hidden layer at all (pure linear model).
# The empty --hidden-sizes "" argument is awkward to pass from Windows PowerShell.
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name arch_linear --stage selection --input-size 32 --hidden-sizes "" --epochs 20

# baseline depth/width for reference: 256 (the run in section 4)

# wider - EXECUTED
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name arch_w512 --stage selection --input-size 32 --hidden-sizes 512 --epochs 20

# two hidden layers - EXECUTED
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name arch_512_256 --stage selection \
  --input-size 32 --hidden-sizes 512,256 --epochs 20
```

然后用选型表（第 5 节）比较它们——**不要**用 `evaluate.py`：

```bash
python src/collect_results.py --results-dir results --stage selection
```

报告结果：`arch_w512` 尽管参数约为 2 倍，验证准确率却低于 256 宽的基线；`arch_512_256` 以约 2.5 倍的参数追平了最佳准确率。这就是保留 256 宽单隐藏层的原因。

### B2. 正则化：dropout 与权重衰减

**可选示例——在所报告的实验中未执行。** 不存在 `reg_dropout` 或 `reg_wd` 记录，所以这里的任何内容都不应被引述为正则化结果。

```bash
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name reg_dropout --stage selection --input-size 32 --hidden-sizes 512 \
  --dropout 0.3 --epochs 20

python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name reg_wd --stage selection --input-size 32 --hidden-sizes 512 \
  --weight-decay 1e-4 --epochs 20
```

如果你真的跑了它们，就在选型表里与 `arch_w512` 对比：如果 `arch_w512` 过拟合（历史 JSON 中训练准确率远高于 `val_accuracy`）而加了正则化的运行没有，那就是为正规化提供依据的证据——如果它们也没有过拟合，那也照实说。正则化并不会自动等于改进。

### B3. 学习率

下面 `lr_1e-4` 与 `lr_3e-3` 是执行过的；`1e-3` 基线是第 4 节的那次运行。

```bash
for lr in 1e-4 3e-4 1e-3 3e-3; do
  python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
    --exp-name lr_${lr} --stage selection --input-size 32 --hidden-sizes 256 \
    --epochs 20 --learning-rate ${lr}
done
```

学习率过高通常表现为打印的每 epoch 那一行里损失持平或震荡；过低则表现为在 20 个 epoch 内稳步但缓慢地改善。

报告结果：`1e-4` 在固定的 20-epoch 预算内收敛过慢（验证准确率低得多），而 `3e-3` 追平了 `1e-3` 的最佳准确率，但轨迹更波动，因此保留 `1e-3`。

### B4. 批大小

**可选示例——在所报告的实验中未执行。** 不存在 `bs_*` 记录。

```bash
for bs in 32 128 512; do
  python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
    --exp-name bs_${bs} --stage selection --input-size 32 --hidden-sizes 256 \
    --epochs 20 --batch-size ${bs}
done
```

---

## 8. 冻结配置，然后在完整官方 75% 上重训

这是两阶段中的第 2 阶段，也是唯一使用整个训练部分的阶段。选型在此时已经结束。

**选型规则。** 取选型表中 `val_accuracy` 最好的配置，检查它的 `val_loss` 是否收敛，并考虑它的参数个数与训练时间。它的 `best_epoch` 就是 `E*`。官方测试集在这一整套流程中都没有参与。

### 8.1 在全部 5334 个训练样本上重训恰好 E* 个 epoch

```bash
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name pre_pad32 \
  --stage final --retrain-from results/experiments/pre_pad32.json \
  --input-size 32 --representation gray --resize aspect_pad --normalization unit \
  --hidden-sizes 256 --activation relu --dropout 0.0 \
  --batch-size 128 --learning-rate 1e-3 --weight-decay 0.0 \
  --seed 42 --device auto
```

这就是输出被报告的那条命令：`pre_pad32` 使用 `aspect_pad`，而 `--retrain-from results/experiments/pre_pad32.json` 从那份选型记录中取出 `E* = 20`。

注意**没有**传什么：`--epochs` 与 `--val-fraction`。`E*` 来自选型记录，而定稿阶段按设计没有验证子集——它在固定 epoch 数下用全部数据训练，没有早停。模型会被重新初始化，所以这不是选型运行的延续。

**写出：**

| 路径 | 内容 |
|---|---|
| `models/pre_pad32_final.pt` | 最终 checkpoint——唯一应当被评估的那一个 |
| `results/experiments/pre_pad32_final.json` | 定稿阶段记录 |
| `results/experiments/pre_pad32_final_history.json` | 每个 epoch 的历史 |

**预期输出形状：**

```text
========================================================================
Task 7-2 MLP training: pre_pad32  [stage: final]
========================================================================
device           : cuda / cpu
preprocessing    : {'input_size': 32, 'resize': 'aspect_pad', 'representation': 'gray',
                    'threshold': None, 'threshold_source': 'none',
                    'polarity': 'auto_dark_bg', 'normalization': 'unit'}
architecture     : 1024 -> 256 -> 7 (relu)
epochs           : <E*>  (E* taken from results/experiments/pre_pad32.json)
dataset root     : <...>/data
split root       : <...>/ME5411_Project-member-c-task7-cnn
train rows       : 5334 (fitting on 5334)
test rows        : 1778 in the shared split (not loaded here; only src/evaluate.py reads the test set)
parameters       : 264,199
epoch   1/<E*>  train loss <...> acc <...>  <t>s
...
epoch <E*>/<E*>  train loss <...> acc <...>  <t>s

training finished: <t>s total, best epoch <n> (train_accuracy=<v>)
final stage: trained for exactly E* = <E*> epochs on all 5334 official training
samples, no validation, no early stopping. This is the checkpoint to evaluate on
the test set, once.
checkpoint       : <...>/models/pre_pad32_final.pt
```

**检查：**

1. `fitting on 5334` 且**没有** `validating on` 部分。如果出现了验证子集，说明 stage 开关没有生效。
2. `epochs : <E*>` 与同一实验在选型记录里显示的 `best_epoch` 一致。如果不一致，你要么把 `--retrain-from` 指到了错误的文件，要么手工改过记录。
3. 每 epoch 那一行**没有** `val loss / val acc` 列——这个阶段没有验证子集。
4. checkpoint 文件名以 `_final` 结尾，且横幅里报告 `--stage` 为 `final`。

### 8.2 在官方测试划分上评估一次

```bash
python src/evaluate.py --checkpoint models/pre_pad32_final.pt \
  --split-file "$SPLIT" --dataset-root "$DATA" \
  --batch-size 256 --timing-batch-size 256 --timing-warmup-batches 5 \
  --timing-single-samples 256 --device auto
```

如果你不小心把它指向选型阶段的 checkpoint，它会拒绝：

```text
refusing to evaluate a stage='selection' checkpoint on the official test set.
The protocol is:
  1. run selection-stage training for candidate configurations;
  2. choose the configuration and E* from validation metrics only;
  3. retrain for E* epochs on the full official 75% with
     train.py --stage final --retrain-from <selection record>;
  4. evaluate THAT checkpoint here, once.
```

这个拒绝就是让测试集不进入选型的护栏。不要把 `--allow-selection-stage` 用在任何你打算报告的结果上。

**写出：**

```text
results/experiments/pre_pad32_final_test.json
results/experiments/pre_pad32_final_test_predictions.csv
results/figures/pre_pad32_final_confusion_matrix.png
results/figures/pre_pad32_final_training_curves.png
results/figures/pre_pad32_final_test_errors.png     (only if there are errors)
```

**预期输出形状：**

```text
========================================================================
Task 7-2 evaluation: pre_pad32
========================================================================
checkpoint       : <...>/models/pre_pad32_final.pt
checkpoint stage : final
epochs trained   : <E*> (E*)
trained on       : 5334 samples (full official 75%)
device           : cuda / cpu
preprocessing    : {...same as training...}
parameter count  : 264,199
test samples     : 1778 (official 25% side of the shared split)

overall accuracy : 0.<...>  (<n>/1778)

 class  support  precision   recall       f1
     0      254     0.<...>  0.<...>  0.<...>
     ...
  macro                  ...       ...  0.<...>

confusion matrix (rows true, columns predicted)
            0       4       7       8       A       D       H
       0   <..>
...

largest confusions
  true <X> -> predicted <Y>: <count> (<p>% of the true <X> samples)

batched inference: <v> ms/sample (<v> samples/s, batch 256, device cuda/cpu)
single-sample    : <v> ms/sample (<v> samples/s, batch 1, device cuda/cpu)
```

**怎么读这个：**

* `checkpoint stage : final` 就是让这个数字可报告的那一行。如果它显示 `selection`，请停下——这个测试数字不是有效的最终估计。
* `preprocessing` 必须与你训练时用的一致。推理会从 checkpoint 重建它，所以这里不匹配就意味着 checkpoint 坏了。
* 混淆矩阵的每一行之和必须分别等于该类的 support（254）。这是一个快速健全性检查，说明矩阵没有标错。
* 混淆矩阵正是 Task 7 有意思的内容所在。对这个字符集，留意 `0` 与 `D`、以及 `8` 与 `0` / `4` 与 `A`：这些是共享笔画的形状。你实际看到的任何情况就是发现。
* `single-sample` 通常比批处理数字慢得多（按样本计）。这是预期之内的：在 batch 1 时每次调用都要付出完整的 Python/调度开销。对于 10 个字符的芯片场景，这才是诚实的延迟。

### 8.3 收集最终表

```bash
python src/collect_results.py --results-dir results --stage final
```

写出 `results/final_summary.csv` 与 `results/figures/final_summary.png`。这里应当只出现冻结的最终模型。

---

## 9. Figure 1 推理，以及可选的 post-hoc 分析

前提：Task 6 的输出必须存在，并且最终配置与官方测试评估都已完成。这一步是**在**所有选型**之后**。

```bash
python src/infer_chip.py --checkpoint models/pre_pad32_final.pt \
  --task6-dir "$TASK6" --crop-kind binary
```

**预期输出形状：**

```text
========================================================================
Figure 1 inference (Task 7-2 MLP): pre_pad32
========================================================================
checkpoint       : <...>/models/pre_pad32_final.pt
task6 dir        : <...>/task6
crop kind        : binary
preprocessing    : {...}
Task 6 reference : HD44780A00 (stored by Tasks 1-6; manual check only)
characters       : 10

  # file                          pred       p  reference
  1 char_01_binary.png               H   0.<...>  H
  2 char_02_binary.png               D   0.<...>  D
  ...
 10 char_10_binary.png               0   0.<...>  0

predicted string : <10 characters>
inference time   : <ms> ms for 10 characters (<ms> ms/character, batch 1, device cuda/cpu)
reference string : HD44780A00
character match  : <n>/10 (<p>%)
NOTE: this comparison is for reporting only. The reference text was not used to
select the model or its preprocessing.
```

**写出：**

```text
results/chip_inference/pre_pad32_chip_predictions.json
results/chip_inference/pre_pad32_chip_predictions.csv
results/figures/pre_pad32_chip_predictions.png
```

**怎么读这个。** `reference` 列来自 Task 6，只是人工核对。预测出的字符串如果与 `HD44780A00` 不同，是正常结果，而且它是整个任务里最有用的结果之一：它量化了 Task 7-3 需要讨论的域差。不要因此回头去改模型。

如果 Task 6 的文件缺失，这一步会以如下信息停下：

```text
Task 6 index not found: <...>/index.csv
Task 7-2 does not segment the chip image itself. Run Tasks 1-6 first and point
--task6-dir at the directory holding index.csv plus char_01_binary.png ...
```

这条信息是预期行为：本模块从不使用另一种算法重新分割芯片。

### 9.1 可选 post-hoc 对比：Figure 1 上 direct resize 与 padding

仅当你为了报告需要它，而且只能在现在做。要比较，你需要第二个冻结的最终模型，它**只**在缩放模式上不同，这意味着在这一步之前要为该变体把第 2 阶段完整重跑一次：

```bash
# a second frozen final model, identical except resize=aspect_pad
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name pad_variant --stage selection \
  --input-size 32 --representation gray --resize aspect_pad \
  --hidden-sizes 256 --epochs 20 --batch-size 128 --learning-rate 1e-3

python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name pad_variant --stage final \
  --retrain-from results/experiments/pad_variant.json \
  --input-size 32 --representation gray --resize aspect_pad \
  --hidden-sizes 256 --batch-size 128 --learning-rate 1e-3

# post-hoc: compare the two frozen models on the chip only
python src/infer_chip.py --checkpoint models/pre_pad32_final.pt \
  --task6-dir "$TASK6" --tag chip_direct
python src/infer_chip.py --checkpoint models/pad_variant_final.pt \
  --task6-dir "$TASK6" --tag chip_pad
```

**这个 post-hoc 的 Figure 1 对比仅供分析，未被用于预处理、模型或超参数选择。** 无论这个对比显示什么，冻结的最终模型都不会改变。请把它作为域差观察写在分析的最后，而不是把它当作选择的理由。

---

## 10. Notebook

```bash
jupyter notebook
```

打开 `notebooks/task7_2_analysis.ipynb`，编辑第一个单元格里的三个路径，使它们与 `$SPLIT`、`$DATA` 和 `$TASK6` 对应，然后**重启并全部运行（Restart & Run All）**。

**预期：** A 节列出类别表和划分表；B 节展示域差裁剪图和预处理对比网格；C 节从 `results/experiments/*.json` 构建**选型**表并绘制验证准确率；D 节按你变动的因素对验证准确率分组；E 节展示冻结最终模型的官方测试结果；F 节展示芯片预测与 post-hoc 对比；G 节只有在你跑了第 12 节时才报告 SVM。

如果某一步还没有运行，notebook 会打印一句话告诉你缺哪条命令。它从不显示占位数字。

---

## 11. 可选——SVM 基线（独立于 MLP）

如果时间紧张，完全可以跳过这一节。没有它 Task 7-2 也是完整的，而且 MLP 才是主路线。**只在 MLP 流水线完成之后再动它**；不能让它把主实验搞复杂。
第 1-10 节中没有任何内容导入 scikit-learn。

注意 `train_svm.py` 没有 `--stage` 开关：它直接在测试划分上评估，所以请把它的测试数字当作次要的基线结果并明确说明，而不是把它混进 MLP 流水线所遵循的选型协议里。

```bash
python src/train_svm.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name svm_hog32 --input-size 32 --feature-source hog \
  --hog-cell 8 --hog-block 2 --hog-bins 9 \
  --kernel rbf --C 10 --gamma scale
```

**预期输出形状：**

```text
feature source   : hog
HOG              : cells 8, blocks 2x2, bins 9 -> 324 features
feature vector   : 324 values per image
train samples    : 5334
test samples     : 1778 (official 25% side of the shared split)
feature matrix   : train (5334, 324), test (1778, 324) (<t>s to extract)

overall accuracy : 0.<...> ...
...
support vectors  : <n>
training time    : <t>s
batched inference: <v> ms/sample (batch 256, cpu)
single-sample    : <v> ms/sample (batch 1, cpu)
```

**写出** `models/svm_hog32_svm.joblib`、`results/experiments/svm_hog32.json`，外加一张混淆矩阵图、一个错误画廊和一份预测 CSV——与 MLP 相同的产出物集合、相同的指标定义。

**检查：**

* `feature vector : 324` 来自几何关系：32x32 图像配 8x8 单元格得到 4x4 单元格网格，步长为 1 的 2x2 块得到 3x3 = 9 个块，每块容纳 `2*2*9 = 36` 个值，所以 `9 * 36 = 324`。
* `support vectors : <n>` 是 SVM 的规模度量。**不要拿它直接与 MLP 的参数个数比较**——它们是不同的单位。JSON 记录 `estimated_stored_floats` 作为可比较的数字。
* SVM 用 scikit-learn 在 CPU 上训练。因此它的耗时与 GPU 上的 MLP 耗时**不**可直接比较；每条记录都注明了它的设备。

如果你想要更宽的对比，还有两个同样诚实的变体：

```bash
# pixels instead of HOG
python src/train_svm.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name svm_pixels32 --input-size 32 --feature-source pixels --kernel rbf --C 10

# cross-validated tuning on the TRAINING side only
python src/train_svm.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name svm_hog32_tuned --input-size 32 --feature-source hog \
  --kernel rbf --tune --tune-C 1,10,100 --tune-gamma scale,0.01,0.001 --cv-folds 3
```

`--tune` 从不触碰官方测试划分；记录会显示搜索空间、胜出的取值，以及为它们提供依据的交叉验证准确率。

可选的 SVM 芯片推理：

```bash
python src/infer_chip_svm.py --model models/svm_hog32_svm.joblib --task6-dir "$TASK6"
```

---

## 12. 「完成」看起来是什么样

| # | 产出物 | 由哪一节产生 |
|---|---|---|
| 1 | `models/<exp>_final.pt` | 第 8.1 节 |
| 2 | 每个配置一条选型记录 | 第 4、6、7 节 |
| 3 | `results/selection_summary.csv` + `selection_summary.png` | 第 5 节 |
| 4 | `results/experiments/<exp>_final.json` + `_final_history.json` | 第 8.1 节 |
| 5 | `results/experiments/<exp>_final_test.json` + 预测 CSV | 第 8.2 节 |
| 6 | `results/figures/<exp>_final_confusion_matrix.png` 等 | 第 8.2 节 |
| 7 | `results/final_summary.csv` + `final_summary.png` | 第 8.3 节 |
| 8 | `results/chip_inference/<exp>_chip_predictions.{json,csv,png}` | 第 9 节 |
| 9 | `results/audit_dataset.json`、`audit_task6.json`、审计图 | 第 3 节 |
| 10 | *（可选）* `results/experiments/svm_*.json` | 第 11 节 |
| 11 | 已执行、含报告表格与图的 notebook | 第 10 节 |

## 13. 整条链路的快速冒烟测试

如果你想在投入完整实验之前确认代码能跑，就用一小片数据。**这些开关产生的结果不得作为正式数字报告**，记录本身也是这样写的（`"limited_smoke_test": true`）：

```bash
# selection stage, 2 epochs, tiny budget
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name smoke --stage selection --input-size 32 --epochs 2

# final stage for the smoke configuration
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name smoke --stage final --retrain-from results/experiments/smoke.json \
  --input-size 32

# a deliberately limited test pass, for wiring only
python src/evaluate.py --checkpoint models/smoke_final.pt \
  --split-file "$SPLIT" --dataset-root "$DATA" --limit-test 200
```

`evaluate.py` 会打印 `WARNING: --limit-test 200 - this is a smoke test, not the official evaluation`，并在 JSON 中存入 `"limited_smoke_test": true`，所以冒烟测试的结果以后永远不会被误当成真实结果。

## 14. 故障排除

| 症状 | 原因 | 修复 |
|---|---|---|
| `ModuleNotFoundError: No module named 'torch'` | 解释器不对 | `conda activate me5411_task72`，然后 `python src/check_env.py` |
| `shared split file not found` | `$SPLIT` 错了 | 它位于 Task 7-1 分支的 `data/splits/split.csv` |
| `does not contain the seven class folders` | `$DATA` 指向了仓库根而不是 `data` | 追加 `/data`，或指向 `data/dataset_2026` |
| `RESULT: verification FAILED` 且伴随重复路径 | `split.csv` 被手工改过 | 从 Task 7-1 分支恢复它；不要手工重新划分 |
| 审计里 `convention check: FAIL` | 预处理约定发生了回归 | 停下来并报告；流水线不再产出 background=0/foreground=1 |
| `--stage final needs --retrain-from` | 定稿阶段没有 E* | 传 `--retrain-from results/experiments/<exp>.json`（来自选型运行） |
| `is a 'final'-stage record, not a selection-stage record` | 把 `--retrain-from` 指到了错误的文件 | 用选型记录（不带 `_final` 后缀的那个） |
| `refusing to evaluate a stage='selection' checkpoint` | 试图测试非最终模型 | 用 `--stage final` 重训，或仅在冒烟测试时用 `--allow-selection-stage` |
| `Task 6 index not found` | Tasks 1-6 还没跑 / `$TASK6` 错了 | 先跑 Tasks 5-6 分支 |
| `representation='binary' needs a threshold` | 忘了阈值 | 加上 `--threshold-from-train` 或 `--threshold 0.5` |
| `polarity must be one of (...)` | 旧的 `auto_white_bg` 取值 | 用 `--polarity auto_dark_bg`；这里没有 deprecated alias |
| `--device cuda was requested but ... is False` | 没有可用的 GPU | 用 `--device auto` 或 `--device cpu` |
| 训练期间出现 CUDA out-of-memory 错误 | 批大小对这块 GPU 太大 | 调低 `--batch-size`（MLP 很小，128 通常放得下） |
| `input size N is not a multiple of the HOG cell size` | SVM 特征几何关系 | 用 `--input-size 32` 或 `64` 配 `--hog-cell 8` |
| SVM 步骤：`needs scikit-learn and joblib` | 可选依赖缺失 | `pip install scikit-learn joblib`，或跳过第 11 节 |
| notebook：`Set CHOSEN to one of: [...]` | 最终评估单元格需要一次选定 | 在那个单元格里设置 `CHOSEN = "<最终实验名>"` |

## 15. 本实现遵循的诚实性规则

值得重申，因为它们是交付物的一部分：

1. 任何地方都没有手工写入的准确率、耗时或混淆矩阵数字。`results/` 和 `models/` 交付时不含结果；只有你运行代码，文件才会出现。
2. 训练只读取 `dataset_2026` 中标记为 `train` 的行，而且实际上完全不加载测试图像。官方测试行只由 `evaluate.py` 读取，而它会拒绝非冻结最终模型的 checkpoint。Task 6 裁剪图只由两个推理脚本读取。
3. 所有配置选择（预处理、架构、超参数、以及 epoch 数 E*）都使用从**训练**一侧切出的验证子集。官方测试集与 Figure 1 从不被用来选择任何东西。
4. 芯片参考文本只在预测存在之后才被比较，且仅用于报告。如果你做 post-hoc 的 Figure 1 对比，它会被如此标注，并且不会改变冻结的配置。
5. 每个默认值在代码中、README 中和本文件中都被标注为实现默认值。它们中没有任何一个被呈现为项目要求。
6. padding 值不可配置，因为 padding **就是**背景，而背景固定为 0。正是「第二套独立约定」曾经让 padding 与极性相矛盾，所以这个选项是被移除而不是被改成正确默认值。
