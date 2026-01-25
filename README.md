# Multimodal Speech Digital Biomarkers for Early Detection of Alzheimer's Disease

This repository contains the official implementation for the paper: **"Multimodal Speech Digital Biomarkers for Early Detection of Alzheimer's Disease"**. 

This study establishes a systematic digital speech phenotyping framework that integrates 238 acoustic/linguistic features with novel cross-modal semantic anchoring quantified via Contrastive Language-Image Pretraining (CLIP) architectures.

## 📂 Repository Structure

### 1. Feature Extraction
Core scripts for extracting multidimensional biomarkers from raw speech data:
- `acoustic_feature_extractor.py`: Extracts acoustic parameters including prosody, rhythmic features, and temporal disfluency.
- `CLIP_score.py`: Quantifies cross-modal semantic mapping between speech transcripts and visual anchors.
- `Feature_Selection_Semantics.py`: Performs dimensionality reduction and identifies key semantic features for clinical classification.

### 2. Statistical Analysis
Scripts used for clinical validation and generating manuscript visualizations:
- `For_Picture_P_value.py`: Statistical testing for significant differences across the Alzheimer's disease spectrum (HC, MCI, AD).
- `For_Picture_Simple_linear_regression.py`: Analyzes the correlation between digital biomarkers and standardized cognitive scores (e.g., MMSE, MoCA).

### 3. Machine Learning & Validation
- `External_validation_set.py`: Evaluates model robustness and generalizability on an independent cohort.

## 🛠️ Requirements
The project is implemented in Python. To install the necessary dependencies:
```bash
pip install numpy pandas scipy scikit-learn librosa torch clip
