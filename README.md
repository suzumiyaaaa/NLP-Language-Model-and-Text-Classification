# NLP Language Model and Text Classification

自然语言处理课程作业二：语言模型与文本分类

## 1. 项目简介

本项目为自然语言处理课程第二次实验作业，基于中文用户评论数据集，实现统计语言模型和多项式朴素贝叶斯情感分类器。

项目以 Python 为主要开发语言，自主实现核心算法，并通过单元测试、参考算法对照、参数优化、数据质量分析及实验可视化验证算法性能。

## 2. 实验任务

- 自主实现 Unigram 和 Bigram 统计语言模型。
- 使用全部数据建立 Bigram 模型并计算测试集困惑度。
- 自主实现多项式朴素贝叶斯分类器。
- 计算正向类别的 Precision、Recall 和 F1。
- 分析数据重复、平滑参数及特征粒度对模型性能的影响。
- 使用 sklearn 验证自主实现的分类器。
- 进行错误分析、模型可解释性分析和实验可视化。

## 3. 数据集

实验使用中文用户评论数据集 `text_classification_data`。

| 数据集 | 正向样本 | 负向样本 | 总样本数 |
|---|---:|---:|---:|
| Train | 4799 | 4801 | 9600 |
| Dev | 593 | 607 | 1200 |
| Test | 608 | 592 | 1200 |
| Total | 6000 | 6000 | 12000 |

原始训练词表包含35,091个不同词语。

考虑到数据集体积及分发权限，原始数据集和包含评论正文的中间数据不包含在本仓库中。

## 4. 核心实验结果

### 4.1 语言模型

| 模型 | 建模数据 | 平滑参数 k | Test PPL |
|---|---|---:|---:|
| Unigram | All | 0.1 | 1096.4823 |
| Bigram | All | 0.1 | 704.4542 |
| Unigram | Train | 0.1 | 1201.8210 |
| Bigram | Train | 0.1 | 1481.3486 |
| Tuned Unigram | Train | 1.0 | 1150.2149 |
| Tuned Bigram | Train | 0.001 | 620.8507 |

通过开发集选择平滑参数，Train Bigram 的测试集困惑度下降58.0888%。

按照课程要求，全数据 Bigram 使用了训练集、开发集和测试集，因此其困惑度不代表独立泛化性能。不同词表与未知词映射条件下的困惑度也不宜直接排名。

### 4.2 朴素贝叶斯分类

| 实验 | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Original-Word | 83.67% | 83.33% | 84.70% | 84.01% |
| Deduplicated-Word | 80.00% | 79.39% | 81.74% | 80.55% |
| Clean-Word | 74.17% | 73.14% | 77.47% | 75.24% |
| Original-Char | 73.67% | 73.17% | 75.82% | 74.48% |
| Clean-Char | 66.33% | 67.59% | 64.47% | 65.99% |
| Tuned Original-Word | 85.00% | 85.55% | 84.70% | 85.12% |

Precision、Recall 和 F1 均针对正向类别计算。

### 4.3 算法正确性验证

- 预处理单元测试：6项全部通过。
- 语言模型单元测试：10项全部通过。
- 朴素贝叶斯单元测试：14项全部通过。
- 自主实现与 sklearn 的五组分类实验预测一致率均为100%。

### 4.4 数据质量分析

- 原始训练集存在1351条冗余样本。
- 训练集中存在24种标签冲突文本。
- 测试集中有331条样本与原始训练集重复，占27.58%。
- 原始模型与清洗模型之间的114条错误净增量中，有90条来自重复测试子集。

数据清洗同时改变了训练样本规模、类别分布及词频信息，因此实验结果不能作为数据重复影响的严格因果估计。

## 5. 实验可视化

本项目共生成16张实验图表，保存在 `results/figures/`。

### 语言模型困惑度对比

![Language Model](results/figures/03_language_model_perplexity.png)

### 语言模型平滑参数分析

![LM Smoothing](results/figures/04_lm_smoothing.png)

### 朴素贝叶斯分类性能

![Classification Performance](results/figures/06_nb_performance.png)

### 分类混淆矩阵

![Confusion Matrix](results/figures/07_confusion_matrix.png)

### 重复数据影响分析

![Overlap Analysis](results/figures/10_overlap_impact.png)

## 6. 项目结构

```text
Homework02/
├── check_data.py
├── preprocess.py
├── language_model.py
├── test_language_model.py
├── evaluate_lm.py
├── tune_language_model.py
├── naive_bayes.py
├── classification_metrics.py
├── test_naive_bayes.py
├── evaluate_nb.py
├── compare_nb.py
├── analyze_results.py
├── visualize.py
├── requirements.txt
├── README.md
├── .gitignore
└── results/
    ├── statistics.json
    ├── processed/
    ├── language_model/
    ├── classification/
    └── figures/
```

## 7. 环境配置

创建 Python 虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 8. 实验复现

准备具有合法使用权限的原始数据集，将文件放置在项目根目录：

```text
data/
├── train.tsv
├── dev.tsv
├── test.tsv
└── vocab.txt
```

依次运行以下程序：

```powershell
python check_data.py
python preprocess.py

python test_language_model.py
python evaluate_lm.py
python tune_language_model.py

python test_naive_bayes.py
python evaluate_nb.py
python compare_nb.py
python analyze_results.py

python visualize.py
```

如果仅需要重新绘制已有实验结果的图表，且汇总统计文件完整，可以直接运行：

```powershell
python visualize.py
```

## 9. 实验结论

实验结果表明，合理选择平滑参数能够显著改善统计语言模型的预测性能。在本次多项式朴素贝叶斯实验中，词级特征比单字特征具有更好的分类效果。

数据重复、训练样本规模、类别分布及参数设置均会影响模型评价结果。此外，朴素贝叶斯的后验概率可能存在过度自信现象。

## 10. 项目用途

本项目用于自然语言处理课程学习、算法实践及实验成果归档。