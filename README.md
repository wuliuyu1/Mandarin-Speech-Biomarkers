# Multimodal Speech Digital Biomarkers for Early Detection of Alzheimer's Disease

本仓库包含了论文 **"Multimodal Speech Digital Biomarkers for Early Detection of Alzheimer's Disease"** 的核心实现代码。本项目建立了一个系统化的数字语音表型框架，通过集成声学特征与基于 CLIP 架构的语义分析，实现对阿尔茨海默病 spectrum 的早期识别。

## 📂 代码结构说明

### 1. 特征提取 (Feature Extraction)
这部分代码负责从原始语音中提取多维度的生物标志物：
- `acoustic_feature_extractor.py`: 提取声学特征（时长、停顿、韵律等）。
- `CLIP_score.py`: 计算语音文本与图像之间的跨模态语义映射得分。
- `Feature Selection Semantics.py`: 对提取的语义特征进行关键特征筛选。

### 2. 统计学分析 (Statistical Analysis)
用于验证特征的临床显著性并生成论文插图数据：
- `For Picture P value.py`: 计算各组间特征的显著性差异（P值分析）。
- `For Picture Simple linear regression.py`: 执行简单线性回归，分析特征与认知得分的相关性。

### 3. 机器学习与验证 (Machine Learning)
- `External validation set.py`: 在独立验证集上评估模型的鲁棒性与泛化能力。

## 🛠️ 环境准备
项目基于 Python 开发，建议环境如下：
```bash
pip install numpy pandas scipy scikit-learn librosa torch clip
