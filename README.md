# Mandarin speech biomarkers for cognitive impairment screening in community-dwelling older adults

## Overview

This study investigates speech biomarkers for cognitive impairment screening in community-dwelling Mandarin-speaking older adults. Participants completed picture-description tasks, from which acoustic, linguistic, and visual-semantic measures were derived.

The study included 769 participants: 203 cognitively healthy participants, 410 participants with mild cognitive impairment, and 156 participants with dementia.

The analysis focuses on:

- Acoustic measures of speech timing, phonatory stability, and spectral characteristics.
- Linguistic measures of fluency, lexical diversity, syntactic organisation, semantic content, and discourse coherence.
- Visual-semantic measures of alignment between speech transcripts and picture content.
- Associations between speech biomarkers, cognitive status, and Montreal Cognitive Assessment (MoCA) scores.
- Machine-learning classification and evaluation using a subject-level held-out validation cohort.

## Repository Contents

The repository provides selected scripts for feature extraction, statistical analysis, and machine-learning evaluation.

| File | Description |
| --- | --- |
| `acoustic_feature_extractor.py` | Extracts acoustic features and MFCC summary statistics from audio recordings, then merges them with an existing linguistic feature table. |
| `Feature Selection Semantics.py` | Extracts Chinese linguistic features using Jieba and Stanza, including fluency, lexical richness, syntactic complexity, semantic information, and discourse measures. |
| `CLIP_score.py` | Computes image–text similarity scores using pretrained AltCLIP and Chinese-CLIP models. |
| `For Picture P value.py` | Performs group comparisons, covariate-adjusted statistical analyses, post-hoc comparisons, and visualisation. |
| `For Picture Simple linear regression.py` | Examines associations between speech features and MoCA scores using standardised predictors, covariate adjustment, robust standard errors, and false discovery rate correction. |
| `External validation set.py` | Performs subject-level discovery/validation splitting, feature selection, classifier evaluation, ablation analyses, and model interpretation. |
| `requirements.txt` | Lists Python package dependencies currently provided with the repository. |
| `LICENSE` | Specifies the terms for use of the released code. |

## Citation

If you use this code or build upon this work in your research, please cite:

> Wu L, Zhang Y, Feng R, et al. Mandarin speech biomarkers for cognitive impairment screening in community-dwelling older adults[J]. Age and Ageing, 2026, 55(12): afag350.

DOI: [10.1093/ageing/afag350](https://doi.org/10.1093/ageing/afag350)

## Research Use and Privacy Statement

**This repository is provided solely for non-commercial scientific research. Commercial use is prohibited. Any use that infringes intellectual property rights, violates personal privacy, or involves the unauthorised collection, use, disclosure, or re-identification of personal data is strictly prohibited.**

Users must obtain all necessary permissions and ethical approvals for any data they process, comply with applicable laws and regulations, and respect the rights of participants and third-party rights holders.

**本仓库仅供非商业性科学研究使用，禁止商业用途。严禁利用本项目侵犯知识产权或个人隐私，严禁未经授权收集、使用、披露个人数据，或对去标识化数据进行个人身份再识别。**

使用者应就所处理的数据取得必要授权和伦理审批，遵守适用法律法规，并尊重研究参与者及第三方权利人的合法权益。
