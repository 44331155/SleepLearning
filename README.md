# 多模态睡眠阶段分类

本项目开发了一个多模态深度学习模型，用于从 EEG、EOG 和 EMG 信号自动识别睡眠阶段（proof-of-concept 实现）。

## 📋 目录

- [系统需求](#系统需求)
- [安装](#安装)
- [项目结构](#项目结构)
- [使用方法](#使用方法)
- [代码说明](#代码说明)
- [结果](#结果)

## 🔧 系统需求

### Python 版本
- Python 3.11 或更高

### Python 包
```
tensorflow>=2.15.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
mne>=1.5.0
pyedflib>=0.1.30
```

## 📦 安装

### 1. 克隆或下载项目

```bash
# 若有 tar.gz 文件
tar -xzf sleep_classification_project.tar.gz
cd sleep_classification
```

### 2. 安装依赖

```bash
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn mne pyedflib
```

或使用 requirements.txt：

```bash
pip install -r requirements.txt
```

### 3. 检查安装

```bash
python3 -c "import tensorflow as tf; import mne; print('Installation successful!')"
```

## 📁 项目结构

```
sleep_classification/
├── README.md                      # 本文件
├── requirements.txt               # Python 依赖
├── PROJECT_SUMMARY.md             # 项目摘要
├── conference_paper.md            # 研究论文
│
├── data/                          # Sleep-EDF 数据
│   ├── SC4001E0-PSG.edf          # PSG 记录
│   └── SC4001EC-Hypnogram.edf    # 睡眠注释
│
├── models/                        # 已训练模型
│   ├── best_model.keras          # 最佳检查点
│   ├── final_model.keras         # 最终模型
│   └── scalers.pkl               # 数据归一化器
│
├── figures/                       # 图片和图表
│   ├── sleep_stage_distribution.png
│   ├── multimodal_signals.png
│   ├── hypnogram.png
│   ├── model_architecture.png
│   └── training_history.png
│
├── results/                       # 训练结果
│   ├── training_history.csv
│   ├── training_summary.txt
│   └── training_log.txt
│
├── model.py                       # 模型结构
├── train.py                       # 训练脚本
├── explore_dataset.py             # 数据探索
├── visualize_data.py              # 生成可视化
├── analyze_results.py             # 结果分析
└── architecture.mmd               # 图表源文件
```

## 🚀 使用方法

### 步骤 1：探索数据（Dataset Exploration）

```bash
# 查看数据集的基本信息
python3 explore_dataset.py
```

输出：
- 显示通道信息、采样率、时长
- 显示睡眠阶段分布
- 保存文件 `dataset_summary.txt`

### 步骤 2：生成可视化

```bash
# 生成各种图表和图片
python3 visualize_data.py
```

输出：
- `figures/sleep_stage_distribution.png` - 睡眠阶段分布图
- `figures/multimodal_signals.png` - EEG、EOG、EMG 信号示例
- `figures/hypnogram.png` - 显示睡眠阶段变化的 Hypnogram

### 步骤 3：训练模型（Model Training）

```bash
# 训练 MultimodalSleepNet 模型
python3 train.py
```

工作流程：
1. 加载并预处理数据
2. 将数据划分为 train/validation/test 集合
3. 构建并训练模型
4. 保存最佳模型和归一化器
5. 展示训练结果

输出：
- `models/best_model.keras` - 最佳模型
- `models/final_model.keras` - 最终模型
- `models/scalers.pkl` - 数据归一化器
- `results/training_history.csv` - 训练历史
- `results/training_log.txt` - 完整日志

预计耗时：约 5-10 分钟（取决于 CPU）

### 步骤 4：分析结果

```bash
# 分析并绘制训练结果图表
python3 analyze_results.py
```

输出：
- `figures/training_history.png` - accuracy、loss、precision、recall 曲线图
- `results/training_summary.txt` - 训练摘要

### 步骤 5：测试模型（可选）

```bash
# 使用新数据测试模型
python3 -c "
from model import build_model
import numpy as np

# 加载模型
model = build_model()
model.load_weights('models/best_model.keras')

# 用示例数据测试
eeg_sample = np.random.randn(1, 3000, 2)
eog_sample = np.random.randn(1, 3000, 1)
emg_sample = np.random.randn(1, 3000, 1)

prediction = model.predict([eeg_sample, eog_sample, emg_sample])
print('Prediction:', prediction)
"
```

## 📝 代码说明

### 1. `model.py` - 模型结构

类：`MultimodalSleepNet`

特性：
- 对 EEG、EOG、EMG 使用并行的 CNN 流
- 基于注意力的融合机制
- 5 类分类（Wake、N1、N2、N3、REM）

用法：
```python
from model import build_model

# 创建模型
model = build_model(num_classes=5, epoch_length=3000)

# 查看结构
model.summary()
```

### 2. `train.py` - 训练脚本

职责：
- 加载并预处理数据
- 归一化信号
- 划分数据集（60% train, 20% val, 20% test）
- 使用回调（early stopping、学习率衰减）训练模型
- 保存模型和结果

重要参数：
```python
EPOCH_LENGTH_SEC = 30          # epoch 长度（秒）
SAMPLING_FREQ = 100            # 采样频率（Hz）
NUM_CLASSES = 5                # 睡眠阶段类别数
```

### 3. `explore_dataset.py` - 数据探索器

职责：
- 分析数据结构
- 显示通道和采样率信息
- 统计每个睡眠阶段的 epoch 数量
- 计算信号统计量

### 4. `visualize_data.py` - 数据可视化

职责：
- 生成饼图显示睡眠阶段分布
- 绘制多模态信号（EEG、EOG、EMG）
- 生成 hypnogram

### 5. `analyze_results.py` - 结果分析

职责：
- 读取并分析训练历史
- 绘制训练曲线
- 生成训练结果摘要报告

## 📊 结果

### 性能指标

| 指标                | 最佳验证集 (Best Validation) | 最终训练集 (Final Training) |
|---------------------|-------------------------------|------------------------------|
| **Accuracy**        | 74.19%                        | 97.80%                       |
| **Loss**            | 1.2942                        | 0.0913                       |
| **Precision**       | 1.0000                        | 0.9780                       |
| **Recall**          | 0.0323                        | 0.9780                       |

### 模型结构

- **总参数量:** 476,171
- **可训练参数:** 473,355
- **不可训练参数:** 2,816

### 训练配置

- **优化器:** Adam (lr=0.001)
- **损失函数:** Categorical Cross-entropy
- **批量大小:** 32
- **最大 epoch 数:** 100
- **Early Stopping:** 耐心值 = 15
- **学习率衰减:** 因子 = 0.5，耐心值 = 5

## 🔍 模型微调

### 更改超参数

在 `train.py` 中修改：

```python
# Learning rate
keras.optimizers.Adam(learning_rate=0.001)  # 修改此值

# Batch size
model.fit(..., batch_size=32)  # 修改此值

# Epochs
model.fit(..., epochs=100)  # 修改此值
```

### 更改模型结构

在 `model.py` 中修改：

```python
# filters 数量
self.eeg_conv1 = layers.Conv1D(64, ...)  # 将 64 改为其他值

# Kernel size
self.eeg_conv1 = layers.Conv1D(..., kernel_size=50)  # 修改 kernel 大小

# Dropout rate
self.eeg_dropout1 = layers.Dropout(0.3)  # 将 0.3 改为其他值
```

## 🐛 故障排查

### 问题：内存不足（Out of Memory）

解决方法：
```python
# 在 train.py 中减小 batch size
model.fit(..., batch_size=16)  # 从 32 降到 16
```

### 问题：模型未收敛

解决方法：
1. 降低学习率
2. 增加正则化（dropout）
3. 使用数据增强

### 问题：Import Error

解决方法：
```bash
# 安装缺失的包
pip install <package_name>

# 或者重新安装所有依赖
pip install -r requirements.txt
```

## 📚 参考文档

- **Conference Paper:** `conference_paper.md`
- **Project Summary:** `PROJECT_SUMMARY.md`
- **Dataset Info:** `dataset_summary.txt`
- **Training Results:** `results/training_summary.txt`

## 🔗 参考资料

1. Sleep-EDF Database: https://www.physionet.org/content/sleep-edfx/1.0.0/
2. PhysioNet: https://www.physionet.org/
3. MNE-Python Documentation: https://mne.tools/
4. TensorFlow Documentation: https://www.tensorflow.org/

## 👨‍💻 作者

**Sumetee Jirapattarasakul**

Date: October 27, 2025

## 📄 许可证

本项目仅用于教育与研究目的。

---

## 🎯 快速开始（新手指南）

```bash
# 1. 安装依赖
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn mne pyedflib

# 2. 探索数据
python3 explore_dataset.py

# 3. 生成可视化
python3 visualize_data.py

# 4. 训练模型（约 5-10 分钟）
python3 train.py

# 5. 分析结果
python3 analyze_results.py

# 完成！查看结果请前往 figures/ 和 results/ 文件夹
```

---

**备注：** 本项目使用单个被试(subject)数据作为概念验证（proof-of-concept）。