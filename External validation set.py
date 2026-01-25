# -*- coding: utf-8 -*-
"""
================================================================================
Cognitive Digital Biomarker Analysis System (npj Digital Medicine - Final Ultra)
================================================================================
项目描述：本系统旨在通过穿戴式设备捕捉的任务诱发信号，构建稳健的认知障碍诊断模型。

[核心科学逻辑流程]:
1. 物理隔离划分 (Discovery vs Validation): 基于受试者ID执行70/30拆分，确保零数据泄露。
2. 三阶段特征演进 (Feature Pipeline):
   - Baseline: 包含59个传统声学、语法及语义SOTA特征。
   - Hybrid (加法): Baseline 融合通过 RLM (组间差异) 与 MoCA (认知相关) 筛选的显著特征。
   - Elite (减法): 在 Hybrid 基础上利用 LassoCV 进行精炼，提取最简高效的“数字签名”。
3. 统计与临床验证:
   - 鲁棒性验证：对比三大特征集在六大算法（LR, SVM, KNN, RF, ET, XGB）下的性能增量。
   - 消融实验：量化语义、语音、跨模态维度的贡献度 (带95% CI与端点小竖线)。
4. 深度可解释性审计:
   - SHAP 签名：博弈论视角下的全局与局部特征贡献方向。
   - RF 重要性：模型内置的不纯度减少贡献度 (固定深蓝配色 + 数值标注)。
   - 故障模式分析：专门针对外部验证集中被漏诊的真实案例进行逆向溯源。
================================================================================
"""

import pandas as pd
import numpy as np
import pingouin as pg
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict, train_test_split, KFold
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression, LassoCV, Lasso
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.manifold import TSNE
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import re
import os
from datetime import datetime
from tqdm import tqdm
import scipy.stats as stats

# ==============================================================================
# [1. 全局配置中心]
# ==============================================================================
warnings.filterwarnings("ignore")
plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'font.family': 'serif',
    'font.serif': ['Times New Roman'] + plt.rcParams['font.serif'],  # 全局优先 Times New Roman
    'font.sans-serif': ['Arial'],
    'pdf.fonttype': 42,
    'ps.fonttype': 42
})
sns.set_style("ticks")

# 路径管理
OUTPUT_ROOT = r"D:\Code\Project\SCI_1\Machine Learnning\NPJ_Integrated_Analysis"
INPUT_DATA_PATH = r'D:\Code\Project\SCI_1\第六次实验结果\clip_text_acoustic_forth.csv'

# 核心常量
TARGET_LABEL = 'label'
ID_COL = 'user_id'
COVARIATES = ['age', 'education_years', 'gender']
RANDOM_SEED = 42

# Baseline 特征库（完整列表，保持不变）
BASELINE_FEATURES_SOTA = [
    'f0_mean', 'n_pauses', 'speech_rate', 'filled_pause_ratio', 'ttr', 'mattr',
    'mfcc_skew_t_20', 'mfcc_skew_t_14', 'f0_min', 'mfcc_kurt_t_37', 'mfcc_mean_t_37', 'mfcc_var_t_5',
    'mfcc_kurt_t_35', 'mfcc_var_t_27', 'mfcc_var_t_34', 'mfcc_skew_t_33', 'mfcc_skew_t_7',
    'mfcc_skew_t_36', 'mfcc_skew_t_35', 'mfcc_kurt_t_25', 'mfcc_skew_t_38', 'deprel_count_nsubj',
    'mfcc_skew_t_29', 'mfcc_var_t_37', 'mfcc_skew_t_28', 'mfcc_kurt_t_19', 'mfcc_skew_t_34', 'mfcc_var_t_16',
    'mfcc_var_t_36', 'mfcc_kurt_t_26', 'marker_count_non_conceptual_contrastive', 'mfcc_skew_t_32',
    'mfcc_skew_t_27', 'mfcc_var_t_35', 'mfcc_skew_t_30', 'mfcc_kurt_t_20', 'mfcc_skew_t_31', 'pos_count_part',
    'mfcc_var_t_8', 'mfcc_kurt_t_24', 'mfcc_kurt_t_15', 'mfcc_kurt_t_28', 'mfcc_skew_t_37', 'mfcc_var_t_25',
    'mfcc_var_t_29', 'mfcc_kurt_t_29', 'mfcc_kurt_t_31', 'mfcc_kurt_t_39', 'mfcc_kurt_t_34', 'mfcc_kurt_t_22',
    'mfcc_var_t_28', 'mfcc_var_t_30', 'mfcc_kurt_t_30', 'mfcc_skew_t_25', 'mfcc_var_t_31', 'mfcc_kurt_t_32',
    'mfcc_kurt_t_33', 'mfcc_kurt_t_38', 'mfcc_kurt_t_21', 'mfcc_skew_t_21'
]

# 宏观模态定义（用于消融实验）
MACRO_DOMAIN_MAPPING = {
    'Semantic Domain': [
        'filled_pause', 'word_fragment', 'deprel_count', 'deprel_ratio', 'dependency',
        'mean_dependency_distance', 'constituency', 'total_chars', 'total_words', 'ttr',
        'mattr', 'brunet_w', 'honore_h', 'pos_count', 'pos_ratio', 'noun_to_verb_ratio',
        'pronoun_to_noun_ratio', 'content_to_function_ratio', 'syntactic_idea_density',
        'marker_count', 'marker_ratio', 'semantic_info_unit_count', 'semantic_idea_density',
        'avg_cosine', 'highly_similar_pair_ratio', 'task_relevant_content_ratio'
    ],
    'Acoustic Domain': [
        'jitter_local', 'shimmer_local', 'intensity_mean', 'hnr_mean', 'f1_mean', 'f2_mean',
        'f3_mean', 'f4_mean', 'n_pauses', 'pause_duration', 'avg_pause_duration', 'pause_rate',
        'silence_duration_s', 'silence_percentage', 'mfcc'
    ],
    'Cross-Modal Domain': ['clip_score', 'altclip_score']
}

# ==============================================================================
# [2. 基础组件函数]
# ==============================================================================

def get_algorithm_suite():
    """返回标准化的六大分类器字典"""
    return {
        'LR': LogisticRegression(max_iter=2000, class_weight='balanced', random_state=RANDOM_SEED),
        'SVM': SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=RANDOM_SEED),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'RF': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=RANDOM_SEED),
        'EXTRATREES': ExtraTreesClassifier(n_estimators=100, class_weight='balanced', random_state=RANDOM_SEED),
        'XGBOOST': XGBClassifier(eval_metric='mlogloss', random_state=RANDOM_SEED)
    }

def format_col_names(name):
    """规范化列名：小写、去空格、下划线替换"""
    return re.sub(r'[^a-zA-Z0-9_]', '_', name.strip().lower())

def save_publication_quality_fig(fig, output_dir, filename):
    """保存符合投稿标准的高清PDF与PNG"""
    fig.savefig(os.path.join(output_dir, f"{filename}.pdf"), bbox_inches='tight')
    fig.savefig(os.path.join(output_dir, f"{filename}.png"), bbox_inches='tight', dpi=300)
    plt.close(fig)

# ==============================================================================
# [3. 队列管理与人口学分析]
# ==============================================================================

def partition_subjects_into_isolated_cohorts(path, output_dir):
    """执行物理隔离划分 70/30"""
    print(f"\n[Step 1] 数据加载与受试者级物理隔离划分...")
    df = pd.read_csv(path)
    df.columns = [format_col_names(c) for c in df.columns]

    meta_cols = [TARGET_LABEL, 'moca', 'mmse', 'age', 'education_years', 'gender']
    numeric_feats = [c for c in df.columns if c not in meta_cols and c != 'user_id' and np.issubdtype(df[c].dtype, np.number)]

    agg_map = {f: 'mean' for f in numeric_feats}
    for m in meta_cols:
        if m in df.columns: agg_map[m] = 'first'

    df_agg = df.groupby('user_id').agg(agg_map).reset_index().dropna(subset=[TARGET_LABEL])
    uids = df_agg['user_id'].unique()
    tr_ids, val_ids = train_test_split(uids, test_size=0.3, random_state=RANDOM_SEED, stratify=df_agg[TARGET_LABEL])

    df_dev = df_agg[df_agg['user_id'].isin(tr_ids)].copy()
    df_val = df_agg[df_agg['user_id'].isin(val_ids)].copy()

    for cohort_df, label in zip([df_dev, df_val], ["Discovery_Internal", "Validation_External"]):
        cohort_df[TARGET_LABEL] = cohort_df[TARGET_LABEL].str.upper()
        summary_rows = []
        for stage in ['HC', 'MCI', 'AD']:
            sub = cohort_df[cohort_df[TARGET_LABEL] == stage]
            if sub.empty: continue
            summary_rows.append({
                'Stage': stage, 'Total': len(sub), 'M': (sub['gender'] == 1).sum(), 'F': (sub['gender'] == 0).sum(),
                'Age_Avg': f"{sub['age'].mean():.2f}",
                'Edu_<=6': len(sub[sub['education_years'] <= 6]),
                'Edu_<=9': len(sub[(sub['education_years'] > 6) & (sub['education_years'] <= 9)]),
                'Edu_<=12': len(sub[(sub['education_years'] > 9) & (sub['education_years'] <= 12)]),
                'Edu_>12': len(sub[sub['education_years'] > 12]),
                'MoCA_Avg': f"{sub['moca'].mean():.2f}"
            })
        pd.DataFrame(summary_rows).to_csv(os.path.join(output_dir, f"Table_Demographics_{label}.csv"), index=False)

    return df_dev, df_val, numeric_feats

# ==============================================================================
# [4. 特征发现引擎]
# ==============================================================================

def identify_statistically_significant_signature(df_dev, all_feats):
    """双重发现逻辑：RLM组间差异 + MoCA回归"""
    print(f"\n[Step 2] 临床特征发现与精炼...")
    cov_formula = "age + education_years + gender"
    stat_log = []

    for f in tqdm(all_feats, desc="  运行临床建模"):
        pa, pb = 1.0, 1.0
        try:
            m1 = smf.rlm(f"Q('{f}') ~ C({TARGET_LABEL}) + {cov_formula}", data=df_dev, M=sm.robust.norms.HuberT()).fit()
            pa = m1.f_test([x for x in m1.params.index if f"C({TARGET_LABEL})" in x]).pvalue
            m2 = smf.ols(f"moca ~ Q('{f}') + {cov_formula}", data=df_dev).fit()
            pb = m2.pvalues[f"Q('{f}')"]
        except:
            pass
        stat_log.append({'feat': f, 'pa': pa, 'pb': pb})

    df_sig = pd.DataFrame(stat_log)
    df_sig['pa_adj'] = multipletests(df_sig['pa'], method='fdr_bh')[1]
    df_sig['pb_adj'] = multipletests(df_sig['pb'], method='fdr_bh')[1]
    hybrid_set = df_sig[(df_sig['pa_adj'] < 0.05) | (df_sig['pb_adj'] < 0.05)]['feat'].tolist()

    le = LabelEncoder()
    y = le.fit_transform(df_dev[TARGET_LABEL])
    X = StandardScaler().fit_transform(df_dev[hybrid_set])
    lasso = LassoCV(cv=5, random_state=RANDOM_SEED).fit(X, y)
    elite_set = [hybrid_set[i] for i, c in enumerate(lasso.coef_) if abs(c) > 1e-4]

    return hybrid_set, (elite_set if elite_set else hybrid_set[:10])

# ==============================================================================
# [5. 可解释性与故障溯源]
# ==============================================================================

def visualize_rf_feature_contribution_styled(df_dev, elite_feats, out_dir):
    """
    绘制 RF 特征重要性图：固定深蓝 #1f77b4 + x轴右侧自动扩展空间 + 完整长方形边框
    """
    print(f"\n[Interpretability] 绘制 RF 特征贡献度分析...")
    le = LabelEncoder()
    y = le.fit_transform(df_dev[TARGET_LABEL])
    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=RANDOM_SEED).fit(
        df_dev[elite_feats], y)

    feat_data = pd.DataFrame({'Feature': elite_feats, 'Score': rf.feature_importances_}).sort_values('Score', ascending=True)

    fig, ax = plt.subplots(figsize=(12, 9))  # 宽度扩大到 12

    bars = ax.barh(feat_data['Feature'], feat_data['Score'], color='#1f77b4', height=0.7)

    # ── 自动扩展 x 轴右侧空间 ────────────────────────────────
    max_score = feat_data['Score'].max()
    right_padding = max_score * 0.1 # 额外空间，与 SHAP bar 统一，可调
    ax.set_xlim(0, max_score + right_padding)

    # 添加柱子末端数值标注
    for b in bars:
        w = b.get_width()
        ax.text(w + 0.001 * max_score,  # 相对位置，更稳健
                b.get_y() + b.get_height() / 2,
                f'{w:.4f}',
                va='center', fontweight='bold', color='#444444', size=9)

    ax.set_title("Intrinsic Feature Importance - Random Forest (Discovery Set)", pad=20)
    ax.set_xlabel("Feature Importance Score (MDI)", fontweight='bold')

    # 完整长方形边框
    ax.spines['top'].set_visible(True)
    ax.spines['right'].set_visible(True)
    ax.spines['bottom'].set_visible(True)
    ax.spines['left'].set_visible(True)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
        spine.set_color('0.15')

    save_publication_quality_fig(fig, out_dir, "08_RF_Feature_Contribution_Analysis")


def perform_systematic_shap_audit(df_dev, df_val, elite_feats, out_dir):
    """
    SHAP 深度审计：全局特征描述与外部集漏诊逆向分析
    修改说明：
    - 统一高度：动态计算 bar 图高度，使其接近 dot 图的实际渲染高度
    - 估算公式：base_height + num_features * per_feature_height
    - 根据你的实测（26特征差37mm），per_feature_height ≈ 0.45 英寸
    """
    print(f"\n[SHAP Audit] 执行黑盒模型审计与外部集故障回溯...")
    le = LabelEncoder().fit(df_dev[TARGET_LABEL])
    y_dev = le.transform(df_dev[TARGET_LABEL])
    y_val = le.transform(df_val[TARGET_LABEL])
    X_dev = StandardScaler().fit_transform(df_dev[elite_feats])
    X_val = StandardScaler().fit_transform(df_val[elite_feats])

    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=RANDOM_SEED).fit(X_dev, y_dev)
    explainer = shap.TreeExplainer(rf)

    class_map = [str(c).upper() for c in le.classes_]
    ad_idx, hc_idx = class_map.index('AD'), class_map.index('HC')

    num_features = len(elite_feats)  # 特征数量，例如 26

    # ── 动态高度计算 ────────────────────────────────
    base_height = 5.0  # 基础高度（标题 + xlabel + padding）
    per_feature_height = 0.45  # 每个特征约 0.45 英寸（根据你 37mm 差距反推 ≈0.45）
    dynamic_height = base_height + num_features * per_feature_height
    print(f"  -> 检测到 {num_features} 个特征，动态设置 bar/dot 图高度为 {dynamic_height:.2f} 英寸")

    # 1. 全局发现集解释
    shap_vals_dev = explainer.shap_values(X_dev)
    shap_ad_dev = shap_vals_dev[ad_idx] if isinstance(shap_vals_dev, list) else shap_vals_dev[:, :, ad_idx]

    for t in ['bar', 'dot']:
        # 使用动态高度
        fig, ax = plt.subplots(figsize=(12, dynamic_height))  # 宽度固定 12，高度动态

        if t == 'dot':
            shap.summary_plot(shap_ad_dev, X_dev, feature_names=elite_feats, plot_type=t, show=False)
        else:
            mean_shap = np.abs(shap_ad_dev).mean(0)
            feat_data = pd.DataFrame({'Feature': elite_feats, 'SHAP': mean_shap}).sort_values('SHAP', ascending=True)

            bars = ax.barh(feat_data['Feature'], feat_data['SHAP'], color='#1f77b4', height=0.9)

            max_shap = feat_data['SHAP'].max()
            right_padding = max_shap * 0.15
            ax.set_xlim(0, max_shap + right_padding)

            for b in bars:
                w = b.get_width()
                ax.text(w + 0.001 * max_shap,
                        b.get_y() + b.get_height() / 2,
                        f'{w:.4f}',
                        va='center', fontweight='bold', color='#444444', size=9)

            ax.set_title("SHAP Global Feature Importance (Bar)", pad=20)
            ax.set_xlabel("Mean |SHAP Value|")

            ax.spines['top'].set_visible(True)
            ax.spines['right'].set_visible(True)
            ax.spines['bottom'].set_visible(True)
            ax.spines['left'].set_visible(True)
            for spine in ax.spines.values():
                spine.set_linewidth(1.2)
                spine.set_color('0.15')

        save_publication_quality_fig(fig, out_dir, f"05_SHAP_Global_Discovery_{t.capitalize()}")

    # 2. 外部验证集错误溯源（同样动态高度）
    y_pred_val = rf.predict(X_val)
    missed_mask = (y_val != hc_idx) & (y_pred_val == hc_idx)
    if np.sum(missed_mask) > 0:
        print(f"  -> 分析外部验证集 {np.sum(missed_mask)} 个临床漏诊案例...")
        shap_vals_val = explainer.shap_values(X_val)
        shap_ad_val = shap_vals_val[ad_idx] if isinstance(shap_vals_val, list) else shap_vals_val[:, :, ad_idx]

        for t in ['bar', 'dot']:
            fig, ax = plt.subplots(figsize=(12, dynamic_height))  # 同动态高度

            if t == 'dot':
                shap.summary_plot(shap_ad_val[missed_mask], X_val[missed_mask], feature_names=elite_feats, plot_type=t,
                                  show=False)
                plt.title(f"Mechanism of External Failure (n={np.sum(missed_mask)})")
            else:
                mean_shap = np.abs(shap_ad_val[missed_mask]).mean(0)
                feat_data = pd.DataFrame({'Feature': elite_feats, 'SHAP': mean_shap}).sort_values('SHAP',
                                                                                                  ascending=True)

                bars = ax.barh(feat_data['Feature'], feat_data['SHAP'], color='#1f77b4', height=0.9)

                max_shap = feat_data['SHAP'].max()
                right_padding = max_shap * 0.15
                ax.set_xlim(0, max_shap + right_padding)

                for b in bars:
                    w = b.get_width()
                    ax.text(w + 0.001 * max_shap,
                            b.get_y() + b.get_height() / 2,
                            f'{w:.4f}',
                            va='center', fontweight='bold', color='#444444', size=9)

                plt.title(f"Mechanism of External Failure (n={np.sum(missed_mask)})")
                ax.set_xlabel("Mean |SHAP Value|")

                ax.spines['top'].set_visible(True)
                ax.spines['right'].set_visible(True)
                ax.spines['bottom'].set_visible(True)
                ax.spines['left'].set_visible(True)
                for spine in ax.spines.values():
                    spine.set_linewidth(1.2)
                    spine.set_color('0.15')

            save_publication_quality_fig(fig, out_dir, f"07_SHAP_External_Error_Analysis_{t.capitalize()}")

# ==============================================================================
# [6. 评估与验证模块]
# ==============================================================================

def visualize_performance_hierarchy(df_dev, f_base, f_hybrid, f_elite, out_dir):
    """对比三大特征集性能增量（箱线图）"""
    print(" -> 评估三阶段特征集演进价值...")
    y = LabelEncoder().fit_transform(df_dev[TARGET_LABEL])
    cv = StratifiedKFold(10, shuffle=True, random_state=RANDOM_SEED)
    labels = [f"Baseline ({len(f_base)})", f"Hybrid ({len(f_hybrid)})", f"Elite ({len(f_elite)})"]

    records = []
    for name, model in get_algorithm_suite().items():
        mapping = {labels[0]: f_base, labels[1]: f_hybrid, labels[2]: f_elite}
        for d_label, f_set in mapping.items():
            pipeline = make_pipeline(StandardScaler(), model)
            scores = cross_val_score(pipeline, df_dev[f_set], y, cv=cv, scoring='roc_auc_ovr_weighted')
            for s in scores: records.append({'Algorithm': name.upper(), 'Set': d_label, 'AUC': s})

    fig, ax = plt.subplots(figsize=(14, 7))
    pal = {labels[0]: '#bdc3c7', labels[1]: '#3498db', labels[2]: '#e74c3c'}
    sns.boxplot(data=pd.DataFrame(records), x='Algorithm', y='AUC', hue='Set', hue_order=labels, palette=pal, width=0.7, ax=ax)
    ax.legend(loc='lower right', frameon=True, title='Feature Set')
    # sns.despine()
    save_publication_quality_fig(fig, out_dir, "02_incremental_gain_comparison")

def perform_macro_domain_ablation(df_dev, elite_feats, out_dir):
    """宏观模态消融实验（条形图 + 按算法箱线图）"""
    print(" -> 运行宏观模态不可替代性分析...")
    le = LabelEncoder()
    y = le.fit_transform(df_dev[TARGET_LABEL])
    cv = StratifiedKFold(10, shuffle=True, random_state=RANDOM_SEED)
    suite = get_algorithm_suite()

    full_auc = {n: cross_val_score(make_pipeline(StandardScaler(), m), df_dev[elite_feats], y, cv=cv, scoring='roc_auc_ovr_weighted') for n, m in suite.items()}
    log = []
    for domain, group in MACRO_DOMAIN_MAPPING.items():
        in_elite = list(set(elite_feats) & set(group))
        if not in_elite: continue
        rem_feats = [f for f in elite_feats if f not in in_elite]
        for name, model in suite.items():
            ablated = cross_val_score(make_pipeline(StandardScaler(), model), df_dev[rem_feats], y, cv=cv, scoring='roc_auc_ovr_weighted')
            for i in range(len(ablated)):
                log.append({'Domain': domain, 'Drop': (full_auc[name][i] - ablated[i]) * 100, 'Algorithm': name.upper()})

    if log:
        df_ab = pd.DataFrame(log)
        order = df_ab.groupby('Domain')['Drop'].mean().sort_values(ascending=False).index
        colors = {dom: '#27ae60' for dom in order}; colors[order[0]] = '#e74c3c'
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(data=df_ab, x='Drop', y='Domain', order=order, palette=colors, ax=ax, errorbar=('ci', 95), capsize=0.15, errwidth=1.5, edgecolor='0.2')
        ax.axvline(0, color='black', lw=1, ls='--')
        save_publication_quality_fig(fig, out_dir, "09_Ablation_Macro_Domains_CI")

        # 按算法分组的箱线图
        print(" -> 生成按算法分组的模态消融箱线图...")
        labels = list(MACRO_DOMAIN_MAPPING.keys())
        pal = {'Semantic Domain': '#bdc3c7', 'Acoustic Domain': '#3498db', 'Cross-Modal Domain': '#e74c3c'}
        fig_box, ax_box = plt.subplots(figsize=(14, 7))
        sns.boxplot(data=df_ab, x='Algorithm', y='Drop', hue='Domain', hue_order=labels, palette=pal, width=0.7, ax=ax_box)
        ax_box.legend(loc='lower right', frameon=True, title='Domain')
        # sns.despine()
        ax_box.set_title("Macro Domain Ablation Impact per Model (AUC Drop %)")
        ax_box.set_ylabel("AUC Drop after Ablation (%)")
        ax_box.set_xlabel("Algorithm")
        save_publication_quality_fig(fig_box, out_dir, "09b_Ablation_Macro_Domains_Per_Model_Boxplot")

    print(" -> 模态消融分析完成")

def perform_single_feature_ablation(df_dev, elite_feats, out_dir):
    """单特征消融实验（带95% CI）"""
    print("\n[新增] 运行单特征级消融实验...")
    le = LabelEncoder()
    y = le.fit_transform(df_dev[TARGET_LABEL])
    cv = StratifiedKFold(10, shuffle=True, random_state=RANDOM_SEED)
    suite = get_algorithm_suite()

    full_auc = {n: cross_val_score(make_pipeline(StandardScaler(), m), df_dev[elite_feats], y, cv=cv, scoring='roc_auc_ovr_weighted') for n, m in suite.items()}
    full_auc_mean_per_fold = np.mean([full_auc[n] for n in suite], axis=0)

    log = []
    for feat in tqdm(elite_feats, desc="单特征消融进度"):
        rem_feats = [f for f in elite_feats if f != feat]
        ablated_auc = {n: cross_val_score(make_pipeline(StandardScaler(), m), df_dev[rem_feats], y, cv=cv, scoring='roc_auc_ovr_weighted') for n, m in suite.items()}
        ablated_auc_mean_per_fold = np.mean([ablated_auc[n] for n in suite], axis=0)
        for i in range(len(ablated_auc_mean_per_fold)):
            drop = (full_auc_mean_per_fold[i] - ablated_auc_mean_per_fold[i]) * 100
            log.append({'Feature': feat, 'Drop': drop})

    if log:
        df_ab = pd.DataFrame(log)
        order = df_ab.groupby('Feature')['Drop'].mean().sort_values(ascending=False).index

        fig, ax = plt.subplots(figsize=(12, 10))

        # 计算每个特征的均值和 95% bootstrap CI
        ci_data = []
        for feat in order:
            drops = df_ab[df_ab['Feature'] == feat]['Drop'].values
            mean_val = drops.mean()

            # 用 scipy bootstrap 计算 95% CI
            res = stats.bootstrap((drops,), np.mean, confidence_level=0.95, n_resamples=1000, method='percentile')
            ci_low, ci_high = res.confidence_interval

            ci_data.append({
                'Feature': feat,
                'mean': mean_val,
                'ci_low': ci_low,
                'ci_high': ci_high
            })

        ci_df = pd.DataFrame(ci_data).set_index('Feature')

        # 绘制条形图
        bars = ax.barh(order, ci_df['mean'], color='#1f77b4', height=0.7)

        # 手动绘制误差棒
        for i, feat in enumerate(order):
            mean_val = ci_df.loc[feat, 'mean']
            err_low = mean_val - ci_df.loc[feat, 'ci_low']
            err_high = ci_df.loc[feat, 'ci_high'] - mean_val
            ax.errorbar(mean_val, i, xerr=[[err_low], [err_high]],
                        fmt='none', ecolor='black', capsize=5, capthick=1.5, elinewidth=1.5)

        # 添加数值标注（可选）
        for i, v in enumerate(ci_df['mean']):
            ax.text(v + 0.5, i, f'{v:.2f}', va='center', fontsize=9, color='black')

        ax.axvline(0, color='black', lw=1, ls='--')
        ax.set_title("Single Feature Ablation: Contribution Ranking (95% CI)")
        ax.set_xlabel("AUC Drop after Removal (%)")
        ax.set_ylabel("Elite Features")

        ax.spines['top'].set_visible(True)
        ax.spines['right'].set_visible(True)
        ax.spines['bottom'].set_visible(True)
        ax.spines['left'].set_visible(True)
        for spine in ax.spines.values():
            spine.set_linewidth(1.2)
            spine.set_color('0.15')

        save_publication_quality_fig(fig, out_dir, "10_Single_Feature_Ablation_Ranking_CI")

    print(" -> 单特征消融图已生成")

# ==============================================================================
# LassoCV 特征稳定性分析
# ==============================================================================

def analyze_lasso_stability(df_dev, f_hybrid, f_elite, exp_dir):
    print("  -> 开始计算特征在 5 折 LassoCV 中的稳定性...")
    le = LabelEncoder()
    y_lasso = le.fit_transform(df_dev[TARGET_LABEL])
    X_lasso = StandardScaler().fit_transform(df_dev[f_hybrid])

    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    selection_count = {feat: 0 for feat in f_hybrid}

    lasso_engine = LassoCV(cv=5, random_state=RANDOM_SEED).fit(X_lasso, y_lasso)
    best_alpha = lasso_engine.alpha_

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_lasso)):
        X_train, X_val = X_lasso[train_idx], X_lasso[val_idx]
        y_train, y_val = y_lasso[train_idx], y_lasso[val_idx]
        lasso_fold = Lasso(alpha=best_alpha, random_state=RANDOM_SEED)
        lasso_fold.fit(X_train, y_train)
        selected_in_fold = [f_hybrid[i] for i, coef in enumerate(lasso_fold.coef_) if abs(coef) > 1e-5]
        for feat in selected_in_fold:
            selection_count[feat] += 1

    stability_df = pd.DataFrame({
        'Feature': list(selection_count.keys()),
        'Selected_Times': list(selection_count.values())
    }).sort_values('Selected_Times', ascending=False)

    stability_df['In_Final_Elite'] = stability_df['Feature'].isin(f_elite).map({True: 'Yes', False: 'No'})
    stability_df.to_csv(os.path.join(exp_dir, "LassoCV_Feature_Stability.csv"), index=False)

    plot_df = stability_df[stability_df['Selected_Times'] > 0].copy()
    fig, ax = plt.subplots(figsize=(10, max(6, len(plot_df) * 0.35)))
    bars = ax.barh(plot_df['Feature'], plot_df['Selected_Times'], color='#1f77b4', height=0.7)

    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.1, bar.get_y() + bar.get_height()/2, f'{int(width)}', va='center', fontsize=9, fontweight='bold')

    ax.set_xlabel("Number of Folds Selected (out of 5)", fontsize=12)
    ax.set_ylabel("Features", fontsize=12)
    ax.set_title("Feature Stability in LassoCV (5-Fold)", fontsize=14, pad=15)
    ax.set_xlim(0, 5.5)

    ax.spines['top'].set_visible(True)
    ax.spines['right'].set_visible(True)
    ax.spines['bottom'].set_visible(True)
    ax.spines['left'].set_visible(True)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
        spine.set_color('0.15')

    ax.grid(axis='x', linestyle='--', alpha=0.3)
    sns.despine(offset=10)
    save_publication_quality_fig(fig, exp_dir, "11_LassoCV_Feature_Stability_Barplot")
    print("  -> 特征稳定性统计与图表已生成")

# ==============================================================================
# [最终外部验证]
# ==============================================================================

def final_external_blind_test_report(df_dev, df_val, elite_feats, out_dir):
    print(f"\n[Validation] 执行最终外部验证集盲测评估...")

    le = LabelEncoder().fit(df_dev[TARGET_LABEL])
    y_dev = le.transform(df_dev[TARGET_LABEL])
    y_val = le.transform(df_val[TARGET_LABEL])
    y_bin = label_binarize(y_val, classes=range(len(le.classes_)))

    fig_roc_multi, ax_roc_multi = plt.subplots(figsize=(10, 8))
    algorithm_colors = {}

    for name, model in get_algorithm_suite().items():
        clf = make_pipeline(StandardScaler(), model).fit(df_dev[elite_feats], y_dev)

        fig_cm, ax_cm = plt.subplots(figsize=(6, 6))
        ConfusionMatrixDisplay.from_predictions(
            y_val,
            clf.predict(df_val[elite_feats]),
            display_labels=le.classes_,
            cmap='Blues',
            ax=ax_cm,
            colorbar=False,
            text_kw={"fontsize": 16, "fontweight": "bold"},
        )
        ax_cm.tick_params(axis='both', which='major', labelsize=14)
        ax_cm.set_title(f"{name.upper()}", fontsize=18, fontweight='bold', pad=15)
        ax_cm.set_xlabel("Predicted Label", fontsize=16, fontweight='bold')
        ax_cm.set_ylabel("True Label", fontsize=16, fontweight='bold')
        save_publication_quality_fig(fig_cm, out_dir, f"CM_External_{name.upper()}")

        probs = clf.predict_proba(df_val[elite_feats])
        fpr, tpr, _ = roc_curve(y_bin.ravel(), probs.ravel())
        auc_value = auc(fpr, tpr)
        line, = ax_roc_multi.plot(fpr, tpr, label=f"{name.upper()} (AUC={auc_value:.3f})", lw=2)
        algorithm_colors[name.upper()] = line.get_color()

    ax_roc_multi.plot([0, 1], [0, 1], '--', color='gray', alpha=0.5)
    ax_roc_multi.legend(loc='lower right', frameon=False)
    ax_roc_multi.set_title("Independent Generalization Performance Report (Multi-class)")
    ax_roc_multi.set_xlabel("False Positive Rate")
    ax_roc_multi.set_ylabel("True Positive Rate")
    save_publication_quality_fig(fig_roc_multi, out_dir, "ROC_External_Validation_Summary_MultiClass")

    print(" → 生成 MCI+AD vs HC 二分类评估...")
    label_map = {'MCI': 1, 'AD': 1, 'HC': 0}
    y_val_binary_str = df_val[TARGET_LABEL].str.upper().map(label_map)
    y_val_binary = y_val_binary_str.astype(int).values

    fig, ax = plt.subplots(figsize=(9, 8))

    for name, model in get_algorithm_suite().items():
        clf = make_pipeline(StandardScaler(), model).fit(df_dev[elite_feats], y_dev)

        y_pred_multi = clf.predict(df_val[elite_feats])
        pred_labels = le.inverse_transform(y_pred_multi)
        y_pred_binary = pd.Series(pred_labels).map(label_map).fillna(0).astype(int).values

        fig_cm_bin, ax_cm_bin = plt.subplots(figsize=(5.8, 5.8))
        ConfusionMatrixDisplay.from_predictions(
            y_val_binary,
            y_pred_binary,
            display_labels=['HC', 'MCI+AD'],
            cmap='Blues',
            ax=ax_cm_bin,
            colorbar=False,
            text_kw={"fontsize": 16, "fontweight": "bold"},
        )
        ax_cm_bin.tick_params(axis='both', which='major', labelsize=14)
        ax_cm_bin.set_title(f"{name.upper()}", fontsize=18, fontweight='bold', pad=15)
        ax_cm_bin.set_xlabel("Predicted Label", fontsize=16, fontweight='bold')
        ax_cm_bin.set_ylabel("True Label", fontsize=16, fontweight='bold')
        save_publication_quality_fig(fig_cm_bin, out_dir, f"CM_Binary_MCIplusAD_vs_HC_{name.upper()}")

        probs = clf.predict_proba(df_val[elite_feats])
        pos_idx = [le.transform([cls])[0] for cls in ['MCI', 'AD']]
        probs_positive = probs[:, pos_idx].sum(axis=1)

        fpr, tpr, _ = roc_curve(y_val_binary, probs_positive)
        roc_auc = auc(fpr, tpr)

        precision, recall, _ = precision_recall_curve(y_val_binary, probs_positive)
        pr_auc = average_precision_score(y_val_binary, probs_positive)

        color = algorithm_colors.get(name.upper(), 'gray')

        ax.plot(fpr, tpr, color=color, lw=2.2, label=f'{name.upper()} ROC (AUC = {roc_auc:.2f})')
        ax.plot(recall, precision, color=color, linestyle='--', lw=2.2, label=f'{name.upper()} PR (AUPRC = {pr_auc:.2f})')

    no_skill = y_val_binary.sum() / len(y_val_binary)
    ax.plot([0, 1], [no_skill, no_skill], color='gray', linestyle=':', alpha=0.7, lw=1.5)
    ax.plot([0, 1], [0, 1], color='gray', linestyle='--', alpha=0.5, lw=1.2)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('1 - Specificity / Recall', fontsize=12)
    ax.set_ylabel('Sensitivity / Precision', fontsize=12)
    ax.legend(loc='lower right', fontsize=10, frameon=True, edgecolor='gray', facecolor='white', framealpha=0.95)
    ax.set_title('ROC and Precision-Recall Curves\n(MCI+AD vs HC - External Validation)', fontsize=13, pad=15)
    ax.grid(True, linestyle='--', alpha=0.3)
    save_publication_quality_fig(fig, out_dir, "ROC_PR_Combined_External_Binary_MCIplusAD_vs_HC")

    print(" → 外部验证报告全部完成")

# ==============================================================================
# [Execution] 实验主循环
# ==============================================================================

def main():
    exp_dir = os.path.join(OUTPUT_ROOT, datetime.now().strftime("%Y-%m-%d_%H-%M"))
    os.makedirs(exp_dir, exist_ok=True)
    print(f"npj 数字化生物标志物分析系统启动. 结果存储至: {exp_dir}")

    df_dev, df_val, all_features = partition_subjects_into_isolated_cohorts(INPUT_DATA_PATH, exp_dir)

    f_base_list = [format_col_names(f) for f in BASELINE_FEATURES_SOTA]
    f_baseline = [f for f in all_features if f in f_base_list]
    print(f"  -> 已提取基线特征 (Baseline): {len(f_baseline)} 维")

    remaining_pool = [f for f in all_features if f not in f_baseline]
    print(f"  -> 从剩余 {len(remaining_pool)} 维特征中筛选显著性特征...")

    f_stat_sig, _ = identify_statistically_significant_signature(df_dev, remaining_pool)
    print(f"  -> 统计学筛选完成，新增显著特征: {len(f_stat_sig)} 维")

    f_hybrid = list(set(f_baseline + f_stat_sig))
    print(f"  -> 混合特征集 (Hybrid) 构建完成: {len(f_hybrid)} 维")

    print(f"  -> 正在从 Hybrid 集合中压榨 Elite 数字化签名...")
    le = LabelEncoder()
    y_lasso = le.fit_transform(df_dev[TARGET_LABEL])
    X_lasso = StandardScaler().fit_transform(df_dev[f_hybrid])
    lasso_engine = LassoCV(cv=5, random_state=RANDOM_SEED).fit(X_lasso, y_lasso)

    f_elite = [f_hybrid[i] for i, coef in enumerate(lasso_engine.coef_) if abs(coef) > 1e-4]

    if len(f_elite) < 5:
        print("  -> [Warn] Lasso 筛选过于严苛，调整策略保留前 10 个贡献特征")
        coef_indices = np.argsort(np.abs(lasso_engine.coef_))[::-1][:10]
        f_elite = [f_hybrid[i] for i in coef_indices]

    print(f"  -> 最终 Elite 特征集确定: {len(f_elite)} 维")

    # LassoCV 稳定性分析
    analyze_lasso_stability(df_dev, f_hybrid, f_elite, exp_dir)

    visualize_performance_hierarchy(df_dev, f_baseline, f_hybrid, f_elite, exp_dir)
    perform_macro_domain_ablation(df_dev, f_elite, exp_dir)
    perform_single_feature_ablation(df_dev, f_elite, exp_dir)

    visualize_rf_feature_contribution_styled(df_dev, f_elite, exp_dir)
    perform_systematic_shap_audit(df_dev, df_val, f_elite, exp_dir)

    print("  -> 生成病理流形可视化 (t-SNE)...")
    X_tsne = StandardScaler().fit_transform(df_dev[f_elite])
    tsne_engine = TSNE(n_components=2, random_state=RANDOM_SEED).fit_transform(X_tsne)
    fig_t, ax_t = plt.subplots(figsize=(8, 7))
    clrs = {'HC': '#27ae60', 'MCI': '#f39c12', 'AD': '#c0392b'}
    for lab, color in clrs.items():
        mask = df_dev[TARGET_LABEL].str.upper() == lab
        ax_t.scatter(tsne_engine[mask, 0], tsne_engine[mask, 1], c=color, label=lab, s=60, alpha=0.7, edgecolors='w')
    ax_t.legend()
    ax_t.set_title("Biolinguistic Pathological Manifold (Discovery Set)")
    save_publication_quality_fig(fig_t, exp_dir, "Manifold_Discovery_Geometry")

    final_external_blind_test_report(df_dev, df_val, f_elite, exp_dir)

    print(f"\n[Done] 发表级实验流程已全部完成。结果路径: {exp_dir}")

if __name__ == "__main__":
    main()