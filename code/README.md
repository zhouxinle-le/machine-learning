# 实验二 · 手写可配置 CNN

使用 `machine-learning` Conda 环境中的 Python（3.10 或更新版本）、NumPy 和 Matplotlib。模型以 NumPy 基础数组运算实现卷积、平均池化、激活、全连接、Softmax 交叉熵和手动反向传播。Matplotlib 用于绘图。

在 `exp_2/code` 下运行：

```powershell
conda activate machine-learning
python -B main.py check --overfit
python -B main.py run --quick
python -B main.py run
```

如果当前 PowerShell 未初始化 Conda，本机也可直接使用该环境的解释器：

```powershell
$ml = Join-Path $env:USERPROFILE '.conda/envs/machine-learning'
$env:PATH = "$ml;$ml/Library/bin;$env:PATH"
& "$ml/python.exe" -B main.py run
```

在只有 Python 3.10 的 Linux 服务器上，可在 `exp_2/code` 下创建环境：

```bash
python3.10 -m venv ../.venv
source ../.venv/bin/activate
python -m pip install 'numpy==2.2.6' 'matplotlib==3.10.8'
python -B main.py run --quick --models base
```

`check` 会用有限差分检查三种激活下的输入和参数梯度。`--overfit` 会额外验证基准模型能否拟合 32 张真实训练图像。`run --quick` 使用 2,048 张训练图像、512 张验证图像和 2 轮训练，用于验证流程。正式运行默认训练 10 轮，批大小 64，SGD 学习率 0.01，训练集和验证集分别为 55,000 和 5,000 张。

## 对照配置

| 模型 | 卷积层数 | 通道数 | 激活 |
|---|---:|---|---|
| `base` | 3 | 8、16、24 | ReLU |
| `shallow` | 2 | 8、16 | ReLU |
| `wide` | 3 | 12、24、32 | ReLU |
| `leaky_relu` | 3 | 8、16、24 | Leaky ReLU，负半轴斜率 0.01 |
| `tanh` | 3 | 8、16、24 | Tanh |

预设模型均使用步长 1、填充 1 的 `3×3` 卷积，前两次卷积激活后使用 `2×2` 平均池化。同一种子下，三个激活对照组使用相同初始权重和批次顺序。默认运行全部五组，也可以指定子集或新增一组自定义配置：

```powershell
python -B main.py run --models base leaky_relu tanh --seeds 42 43 44
python -B main.py run --quick --channels 8 16 24 32 --activation tanh --pool-after 1 2 3
```

`--channels` 每给一个通道数即增加一层卷积。`--pool-after` 指定池化所处的卷积层号，从 1 开始。省略时默认在前两层后池化，单卷积层模型默认在第一层后池化。传入空的 `--pool-after` 可关闭池化。

## 数据与结果

程序将官方 IDX 压缩文件下载到 `exp_2/data/fashion-mnist` 并校验。如需离线运行，把四个 `.gz` 文件放入该目录，或使用 `--data-dir` 指定已有的数据目录。数据来源见 [Zalando Research Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist#get-the-data)。

结果默认保存在 `exp_2/results/<时间戳>`。`comparison.csv` 汇总各组验证准确率、参数量和每次运行的平均训练总耗时，`curves.png` 对比训练损失和验证准确率。每次运行单独保存 `history.csv` 和最佳验证权重 `best_model.npz`。程序按平均最佳验证准确率选配置，再用该配置的第一个预先指定种子对应的最佳权重评估全部 10,000 张测试图像，生成 `test_metrics.json`、混淆矩阵及误分类示例。
