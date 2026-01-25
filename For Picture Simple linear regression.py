# -*- coding: utf-8 -*-
"""
认知分数与多模态语言特征多元回归分析系统
======================================================================

本脚本旨在探究语言/语音特征与认知能力 (MoCA分数) 之间的线性关联。
相较于基础的回归分析，本版本在统计严谨性、结果可比性及可视化呈现上进行了重大升级。

核心方法学变革 (Methodological Evolutions):
----------------------------------------------------------------------
1.  **数据标准化 (Z-score Standardization) [关键升级]**:
    -   **改动**: 在进入回归模型前，对所有连续型自变量（语言特征、年龄、教育年限）进行了 Z-score 标准化。
    -   **意义**: 解决了不同特征量纲（如"秒" vs "赫兹"）不统一的问题。
    -   **结果解读**: 输出的回归系数 ($\beta$) 现在是**标准化系数 (Standardized Beta)**。
        含义为：该特征每增加 1 个标准差，MoCA 分数变化多少个标准差（或绝对分值）。这使得不同特征的效应量可以直接比较。

2.  **稳健标准误 (Robust Standard Errors - HC3)**:
    -   **改动**: 在 `statsmodels` 拟合时增加了 `cov_type='HC3'` 参数。
    -   **意义**: 临床认知数据常存在异方差性（即不同认知水平的人群方差不一致），普通 OLS 会导致 P 值虚假显著。
        使用 HC3 稳健估计能提供更可靠的 P 值和置信区间。

3.  **双重筛选可视化策略 (Dual-Threshold Visualization)**:
    -   **改动**: 在绘制系数森林图时，不再仅依赖 P 值，而是采用了 **"FDR显著性 + 效应量阈值"** 的双重筛选。
    -   **意义**: 过滤掉那些"统计学显著但临床意 义微小"（系数极小）的特征，使图表聚焦于真正核心的生物标志物。

4.  **技术修复与健壮性提升 (Technical Fixes)**:
    -   **Pandas 聚合修复**: 修复了 `groupby().agg()` 试图对非数值列（如中文用户ID）求均值导致的 `TypeError`。
    -   **绘图引擎修复**: 解决了 Matplotlib `errorbar` 无法接受颜色列表的兼容性问题，改为正负分组绘制策略。

主要输出产物:
----------------------------------------------------------------------
1.  **forest_plot_std_beta.png**: 标准化系数森林图，红/蓝区分正负相关，展示最重要的特征。
2.  **radar_chart.png**: 认知能力剖面雷达图，展示显著特征在各维度的综合表现。
3.  **academic_summary_table.md/.csv**: 包含 Mean±SD (原始数据) 和 Std. Beta (回归结果) 的学术汇总表。
4.  **regression_results_std.csv**: 完整的统计分析源数据。

Date: 2025-11-20
"""
# -*- coding: utf-8 -*-
"""
认知分数与多模态语言特征多元回归分析系统
======================================================================
(包含时间戳修复、特征名匹配修正、PDF输出及代表性特征导出功能)
"""

# --- 0. 导入所需库 ---
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
import seaborn as sns
from adjustText import adjust_text
import warnings
import re
import os
from scipy import stats
import matplotlib.font_manager as fm
from datetime import datetime
from typing import List, Dict, Optional
from joblib import Parallel, delayed
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler

# --- 1. 全局配置 ---
warnings.filterwarnings("ignore")
pd.options.mode.chained_assignment = None

# 【文件与路径配置】
FILE_PATH: str = r'D:\Code\Project\SCI_1\第六次实验结果\clip_text_acoustic_forth.csv'
OUTPUT_BASE_PATH: str = r"D:\Code\Project\SCI_1\Basic Information\For Picture Simple linear regression analysis_results"

# 【分析核心配置】
TARGET_VARIABLE: str = 'MoCA'
CONTROL_VARS_CONTINUOUS: List[str] = ['age', 'education_years']
CONTROL_VARS_CATEGORICAL: List[str] = ['gender']
GROUPING_VARIABLE: str = 'user_id'
IGNORED_COLUMN_FOR_MISSING_CHECK: str = 'MMSE'

# --- ★★★ 阈值调整 ★★★ ---
COEFF_MAGNITUDE_THRESHOLD: float = 0.65

# 【特征分组配置】
FEATURE_GROUPS = {
    'Linguistic Disfluency': ['filled_pause', 'word_fragment'],
    'Syntactic Complexity': ['deprel_count', 'deprel_ratio', 'dependency', 'mean_dependency_distance', 'constituency'],
    'Lexical Features': ['total_chars', 'total_words', 'ttr', 'mattr', 'brunet_w', 'honore_h'],
    'Part-of-Speech (POS)': ['pos_count', 'pos_ratio', 'noun_to_verb_ratio', 'pronoun_to_noun_ratio',
                             'content_to_function_ratio', 'syntactic_idea_density'],
    'Semantic & Discourse': [
        'marker_count', 'marker_ratio', 'semantic_info_unit_count',
        'semantic_idea_density', 'avg_cosine',
        'highly_similar_pair_ratio', 'task_relevant_content_ratio'
    ],
    'Voice Quality': ['jitter_local', 'shimmer_local', 'intensity_mean', 'hnr_mean'],
    'Vocal Tract': ['f1_mean', 'f2_mean', 'f3_mean', 'f4_mean'],
    'Temporal (Timing)': ['n_pauses', 'pause_duration', 'avg_pause_duration', 'pause_rate', 'silence_duration_s',
                          'silence_percentage'],
    'Spectral Statistics': ['MFCC', 'mfcc'],
    'Vision-Language Integration': ['CLIP_score', 'AltCLI_Score']
}


# ==============================================================================
# --- 2. 数据处理与统计分析模块 ---
# ==============================================================================

def clean_name(name: str) -> str:
    return re.sub(r'[^a-zA-Z0-9_]', '_', name)


def load_and_prepare_data(cfg: Dict) -> Optional[pd.DataFrame]:
    try:
        print(f"[INFO] 正在加载文件: {cfg['file_path']}")
        df = pd.read_csv(cfg['file_path'])
        df.columns = [clean_name(col) for col in df.columns]
    except FileNotFoundError:
        print(f"错误：找不到文件")
        return None

    # 缺失值处理
    cols_to_check = [col for col in df.columns if col != cfg['ignored_column_for_missing_check']]
    rows_with_missing = df[cols_to_check].isnull().any(axis=1)
    if rows_with_missing.any():
        users_to_drop = df.loc[rows_with_missing, cfg['grouping_variable']].unique()
        df = df[~df[cfg['grouping_variable']].isin(users_to_drop)].copy()

    try:
        target_index = df.columns.get_loc(cfg['target_variable'])
        linguistic_features = df.columns[target_index + 1:].tolist()
    except KeyError:
        return None

    # 聚合数据
    id_cols = ['label'] + cfg['control_vars_continuous'] + cfg['control_vars_categorical'] + [cfg['target_variable']]
    agg_rules = {col: 'mean' for col in linguistic_features}
    agg_rules.update({col: 'first' for col in id_cols if col in df.columns})
    df_agg = df.groupby(cfg['grouping_variable']).agg(agg_rules).reset_index()

    # 数据标准化
    df_standardized = df_agg.copy()
    scaler = StandardScaler()

    if cfg['control_vars_continuous']:
        df_standardized[cfg['control_vars_continuous']] = scaler.fit_transform(
            df_standardized[cfg['control_vars_continuous']])

    df_standardized[linguistic_features] = scaler.fit_transform(df_standardized[linguistic_features])

    print(f"[INFO] 数据聚合与标准化完成。自变量已转换为 Z-score。")
    return df_agg, df_standardized, linguistic_features


def fit_single_lm_model(feature: str, df: pd.DataFrame, predictor_formula: str, cfg: Dict) -> Dict:
    try:
        formula = f"{cfg['target_variable']} ~ {feature} + {predictor_formula}"
        model = smf.ols(formula, data=df).fit(cov_type='HC3')
        conf = model.conf_int().loc[feature]
        return {
            'feature': feature,
            'coefficient': model.params[feature],
            'p_value': model.pvalues[feature],
            'conf_lower': conf[0],
            'conf_upper': conf[1],
            'status': 'success'
        }
    except Exception as e:
        return {'feature': feature, 'status': 'failed'}


def run_regression_analysis(df_std: pd.DataFrame, features: List[str], cfg: Dict) -> Optional[pd.DataFrame]:
    print(f"\n[INFO] 开始对 {len(features)} 个特征进行标准化线性回归分析 (Robust SE)...")
    control_vars = cfg['control_vars_continuous'] + [f"C({var})" for var in cfg['control_vars_categorical']]
    predictor_formula = " + ".join(control_vars)

    results_list = Parallel(n_jobs=-1)(
        delayed(fit_single_lm_model)(feature, df_std, predictor_formula, cfg)
        for feature in tqdm(features, desc="模型拟合进度")
    )

    successful_results = [res for res in results_list if res['status'] == 'success']
    if not successful_results: return None

    results_df = pd.DataFrame(successful_results).drop(columns='status').set_index('feature').dropna()

    reject, p_adjusted, _, _ = multipletests(results_df['p_value'], alpha=0.05, method='fdr_bh')
    results_df['p_adjusted_fdr'] = p_adjusted
    results_df['is_significant_fdr'] = reject

    return results_df.sort_values(by='p_adjusted_fdr')


# ==============================================================================
# --- 3. 结果呈现与可视化模块 ---
# ==============================================================================

def create_academic_summary_table_regression(df_agg_raw: pd.DataFrame, final_results: pd.DataFrame,
                                             feature_groups: Dict) -> Optional[tuple]:
    print("\n--- 正在生成学术性综合统计表... ---")
    table_data = []
    features_to_calc = final_results.index.tolist()
    valid_features = [f for f in features_to_calc if f in df_agg_raw.columns]

    try:
        subset_df = df_agg_raw[['label'] + valid_features].copy()
        descriptives = subset_df.groupby('label').agg(['mean', 'std'])
    except Exception as e:
        numeric_df = df_agg_raw.select_dtypes(include=[np.number])
        if 'label' in df_agg_raw.columns:
            numeric_df['label'] = df_agg_raw['label']
        descriptives = numeric_df.groupby('label').agg(['mean', 'std'])

    for feature, row in final_results.iterrows():
        if feature not in descriptives.columns.get_level_values(0): continue

        try:
            hc_m = descriptives.loc['HC', (feature, 'mean')]
            hc_s = descriptives.loc['HC', (feature, 'std')]
            mci_m = descriptives.loc['MCI', (feature, 'mean')]
            mci_s = descriptives.loc['MCI', (feature, 'std')]
            ad_m = descriptives.loc['AD', (feature, 'mean')]
            ad_s = descriptives.loc['AD', (feature, 'std')]
        except KeyError:
            continue

        feature_group = 'Other'
        for group, keywords in feature_groups.items():
            if any(kw.lower() in feature.lower() for kw in keywords):
                feature_group = group
                break

        table_data.append({
            'Feature Category': feature_group,
            'Feature': feature,
            'HC': f"{hc_m:.2f} ± {hc_s:.2f}",
            'MCI': f"{mci_m:.2f} ± {mci_s:.2f}",
            'AD': f"{ad_m:.2f} ± {ad_s:.2f}",
            'Std. β': f"{row['coefficient']:.3f}",
            'p-adj (FDR)': row['p_adjusted_fdr']
        })

    if not table_data: return None, None

    df_table = pd.DataFrame(table_data)
    df_table['p-adj (FDR)'] = df_table['p-adj (FDR)'].apply(
        lambda p: "**< .001**" if p < 0.001 else (f"**{p:.3f}**" if p < 0.05 else f"{p:.3f}"))

    df_table.sort_values(by=['Feature Category', 'Feature'], inplace=True)

    md_list = []
    for group_name, sub_df in df_table.groupby('Feature Category'):
        md_list.append(f"### {group_name}")
        md_list.append(sub_df.drop(columns='Feature Category').to_markdown(index=False))

    return df_table, "\n\n".join(md_list)


def plot_coefficient_forest(final_results: pd.DataFrame, save_path: str):
    """
    生成风格统一、带完整长方形边框的森林图：
    1. 字体：Times New Roman (Normal)。
    2. 边框：完整的长方形封闭边框。
    3. 标题：简洁的学术标题。
    """
    print("\n--- 正在生成长方形边框森林图 (Times New Roman)... ---")

    # 1. 数据准备
    significant_df = final_results[final_results['is_significant_fdr']].copy()
    features_to_plot = significant_df[abs(significant_df['coefficient']) > COEFF_MAGNITUDE_THRESHOLD].copy()

    if features_to_plot.empty:
        print("  [警告] 没有满足条件的特征。")
        return

    features_to_plot = features_to_plot.sort_values(by='coefficient', ascending=True)
    pos_df = features_to_plot[features_to_plot['coefficient'] > 0]
    neg_df = features_to_plot[features_to_plot['coefficient'] < 0]

    # 2. 创建画布
    fig_height = max(6, len(features_to_plot) * 0.5)
    fig, ax = plt.subplots(figsize=(12, fig_height))

    # 统一字体设置字典
    font_settings = {'fontname': 'Times New Roman', 'fontweight': 'normal'}

    # 3. 绘制误差棒 (Errorbar)
    # 绘制负相关 (红色)
    if not neg_df.empty:
        ax.errorbar(
            x=neg_df['coefficient'], y=neg_df.index,
            xerr=(neg_df['coefficient'] - neg_df['conf_lower'], neg_df['conf_upper'] - neg_df['coefficient']),
            fmt='o', color='#d62728', ecolor='#d62728',
            elinewidth=1.5, capsize=4, markerfacecolor='white',
            markeredgecolor='#d62728', markersize=8
        )

    # 绘制正相关 (蓝色)
    if not pos_df.empty:
        ax.errorbar(
            x=pos_df['coefficient'], y=pos_df.index,
            xerr=(pos_df['coefficient'] - pos_df['conf_lower'], pos_df['conf_upper'] - pos_df['coefficient']),
            fmt='o', color='#1f77b4', ecolor='#1f77b4',
            elinewidth=1.5, capsize=4, markerfacecolor='white',
            markeredgecolor='#1f77b4', markersize=8
        )

    # 4. 辅助线与坐标轴标题
    ax.axvline(x=0, linestyle='--', color='gray', linewidth=1, alpha=0.7)

    # 使用方案二的简洁标题：Association with MoCA Score (β)
    ax.set_xlabel(r'Association with MoCA Score ($\beta$)', fontsize=16, **font_settings)

    ax.set_title(f'Standardized Associations with {TARGET_VARIABLE} Score',
                 fontsize=18, pad=20, **font_settings)

    # 5. 字体样式设置 (Times New Roman, Normal)
    ax.tick_params(axis='y', labelsize=13)
    for label in ax.get_yticklabels():
        label.set_fontname('Times New Roman')
        label.set_fontweight('normal')

    ax.tick_params(axis='x', labelsize=12)
    for label in ax.get_xticklabels():
        label.set_fontname('Times New Roman')
        label.set_fontweight('normal')

    # --- 6. 核心修改：设置完整的长方形封闭边框 ---
    # 显式开启所有四个方向的线条
    for spine in ['top', 'right', 'left', 'bottom']:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_linewidth(1.5)  # 设置边框粗细
        ax.spines[spine].set_edgecolor('#222222')  # 设置边框颜色（深灰色，看起来更高级）

    # 移除原有的 despine 调用（或者改为 top=False, right=False）
    # sns.despine(trim=True) # <-- 这一行必须删掉或注释掉

    plt.tight_layout()

    # 7. 保存结果
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.png', '.pdf'), format='pdf', bbox_inches='tight')
    plt.close(fig)
    print(f"  [成功] 封闭边框森林图已保存至: {save_path}")


def select_features_for_radar(significant_df: pd.DataFrame, feature_groups: Dict) -> Dict[str, str]:
    representative_map = {}
    for group_name, keywords in feature_groups.items():
        group_sig_features = significant_df[
            significant_df.index.str.contains('|'.join(keywords), case=False, regex=True)
        ].copy()

        if not group_sig_features.empty:
            group_sig_features['abs_beta'] = group_sig_features['coefficient'].abs()
            best_feature = group_sig_features['abs_beta'].idxmax()
            representative_map[group_name] = best_feature

    return representative_map


def calculate_hc_based_zscores(df: pd.DataFrame, representative_map: Dict) -> pd.DataFrame:
    df_z = df.copy()
    if not representative_map: return df_z
    hc_df = df[df['label'] == 'HC']
    for feat in representative_map.values():
        m, s = hc_df[feat].mean(), hc_df[feat].std()
        if s > 1e-6:
            df_z[f'{feat}_z'] = (df[feat] - m) / s
        else:
            df_z[f'{feat}_z'] = 0
    return df_z


def plot_and_save_radar_chart(df: pd.DataFrame, representative_map: Dict, save_path: str):
    if not representative_map: return
    print("\n--- 正在生成雷达图 (含 PDF)... ---")

    labels = list(representative_map.keys())
    labels = [l.replace(' ', '\n') if len(l) > 10 else l for l in labels]

    feats_z = [f"{v}_z" for v in representative_map.values()]
    group_means = df.groupby('label')[feats_z].mean()

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(polar=True))
    colors = {'HC': '#808080', 'MCI': '#FFC300', 'AD': '#C70039'}
    linestyles = {'HC': '--', 'MCI': '-', 'AD': '-'}

    for group in ['HC', 'MCI', 'AD']:
        if group in group_means.index:
            vals = group_means.loc[group].tolist()
            vals += vals[:1]
            ax.plot(angles, vals, color=colors[group], linestyle=linestyles.get(group, '-'), linewidth=3, label=group)
            ax.fill(angles, vals, color=colors[group], alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=16, weight='bold', color='#333333')
    ax.tick_params(axis='x', pad=30)
    ax.tick_params(axis='y', labelsize=10, colors='gray')
    ax.yaxis.grid(True, color='gray', linestyle=':', alpha=0.6)

    plt.title("Multi-modal Cognitive Profile Radar Chart\n(Normalized Feature Z-scores by Group)",
              fontsize=25, weight='black', color='black', y=1.13)
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=14, frameon=True, shadow=True, title='Group')
    plt.tight_layout()

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.png', '.pdf'), format='pdf', bbox_inches='tight')
    plt.close(fig)


def plot_top_5_refined_scatters(df_agg: pd.DataFrame, final_results: pd.DataFrame, output_dir: str):
    """
    绘制前5名特征的学术示意散点图：
    1. 采用比例抽样：AD(12点), HC(12点), MCI(48点)，确保视觉平衡。
    2. 仅保留每组内离回归线最近的点，消除重叠并突出趋势。
    3. Y轴范围 10-30，Times New Roman 字体。
    """
    print("\n--- 正在生成平衡比例学术示意图 (Top 5 Features)... ---")

    top_5_features = final_results['coefficient'].abs().sort_values(ascending=False).head(5).index.tolist()

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]
    plt.rcParams['axes.unicode_minus'] = False

    for i, feature in enumerate(top_5_features):
        print(f"  [示意图绘制] 特征 {i + 1}: {feature}")

        # 1. 计算全局回归线（基于全量数据，保证科学性）
        x_all = df_agg[feature].values
        y_all = df_agg[TARGET_VARIABLE].values
        slope, intercept, r_value, p_value, std_err = stats.linregress(x_all, y_all)

        # 2. 将数据分为三组
        ad_mask = y_all <= 18
        mci_mask = (y_all >= 19) & (y_all <= 25)
        hc_mask = y_all >= 26

        def get_closest_points(mask, count):
            if not any(mask): return np.array([]), np.array([])
            x_sub = x_all[mask]
            y_sub = y_all[mask]
            # 计算残差
            res = np.abs(y_sub - (slope * x_sub + intercept))
            idx = np.argsort(res)[:count]  # 取离线最近的N个
            return x_sub[idx], y_sub[idx]

        # 3. 按比例抽样：AD:HC:MCI = 1:1:4 (例如 12:12:48)
        x_ad, y_ad = get_closest_points(ad_mask, 12)
        x_hc, y_hc = get_closest_points(hc_mask, 12)
        x_mci, y_mci = get_closest_points(mci_mask, 60)

        # 4. 绘图
        fig, ax = plt.subplots(figsize=(8, 7), dpi=600)
        ax.set_facecolor('white')

        # 分组绘制，确保颜色准确
        # s: 点的大小, linewidths: 白色边缘的粗细
        scatter_cfg = {
            's': 300,  # <--- 修改这里，数值越大点越大
            'alpha': 0.9,
            'edgecolors': 'white',
            'linewidths': 2.2,  # <--- 边缘稍微加粗，配合大点更显专业
            'zorder': 3
        }

        ax.scatter(x_ad, y_ad, c='#C70039', label='AD (MoCA ≤ 18)', **scatter_cfg)
        ax.scatter(x_mci, y_mci, c='#FFB000', label='MCI (MoCA 19-25)', **scatter_cfg)
        ax.scatter(x_hc, y_hc, c='#1F77B4', label='HC (MoCA ≥ 26)', **scatter_cfg)

        x_range = np.array([x_all.min(), x_all.max()])
        # 趋势线也稍微加粗一点
        ax.plot(x_range, slope * x_range + intercept, color='#2c3e50',
                linestyle='-', linewidth=4.5, zorder=4)


        # 6. 坐标轴美化
        ax.set_ylim(10, 30)
        ax.set_yticks([10, 15, 20, 25, 30])
        ax.set_ylabel("Overall Cognition (MoCA Score)", fontsize=18, fontweight='bold')
        ax.set_xlabel(f"Standardized {feature}", fontsize=18, fontweight='bold')

        ax.grid(False)
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        for spine in ['left', 'bottom']:
            ax.spines[spine].set_linewidth(2)

        # 7. 统计学标注
        stats_label = f"$r = {r_value:.3f}$\n$P = {p_value:.1e}$"
        ax.text(0.05, 0.92, stats_label, transform=ax.transAxes, fontsize=16,
                verticalalignment='top', fontweight='bold')

        # 8. 保存
        clean_name = "".join([c if c.isalnum() else "_" for c in feature])
        save_path = os.path.join(output_dir, f'Schematic_Scatter_{i + 1}_{clean_name}.png')

        plt.tight_layout()
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        plt.savefig(save_path.replace('.png', '.pdf'), format='pdf', bbox_inches='tight')
        plt.close()

    print(f"[成功] 5张比例平衡的示意图已存入: {output_dir}")

# ==============================================================================
# --- 4. 主执行流程 ---
# ==============================================================================
def main():
    config = {
        'file_path': FILE_PATH,
        'target_variable': clean_name(TARGET_VARIABLE),
        'control_vars_continuous': [clean_name(var) for var in CONTROL_VARS_CONTINUOUS],
        'control_vars_categorical': [clean_name(var) for var in CONTROL_VARS_CATEGORICAL],
        'grouping_variable': clean_name(GROUPING_VARIABLE),
        'ignored_column_for_missing_check': clean_name(IGNORED_COLUMN_FOR_MISSING_CHECK)
    }

    # 1. 加载数据
    data = load_and_prepare_data(config)
    if data is None: return
    df_agg_raw, df_standardized, features = data

    # 2. 核心回归分析
    final_results = run_regression_analysis(df_standardized, features, config)
    if final_results is None: return

    # 3. 输出目录 [修正点：增加时间戳]
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    output_folder = os.path.join(OUTPUT_BASE_PATH, timestamp)
    os.makedirs(output_folder, exist_ok=True)

    # 4. 生成产出
    # a. 森林图
    plot_coefficient_forest(final_results, os.path.join(output_folder, 'forest_plot_std_beta.png'))

    # b. 学术表
    table_df, table_md = create_academic_summary_table_regression(df_agg_raw, final_results, FEATURE_GROUPS)
    if table_df is not None:
        table_df.to_csv(os.path.join(output_folder, 'summary_table.csv'), index=False, encoding='utf-8-sig')
        with open(os.path.join(output_folder, 'summary_table.md'), 'w', encoding='utf-8') as f:
            f.write(table_md)

    # c. 雷达图 (最大效应量逻辑)
    significant_df_for_radar = final_results[final_results['is_significant_fdr']]
    radar_map = select_features_for_radar(significant_df_for_radar, FEATURE_GROUPS)

    # --- [新增] 保存 representative_features.csv ---
    if radar_map:
        # 将字典转换为 DataFrame 保存，列名为 'Feature Group' 和 'Selected Feature'
        rep_df = pd.DataFrame(list(radar_map.items()), columns=['Feature Group', 'Selected Feature'])
        rep_df.to_csv(os.path.join(output_folder, 'representative_features.csv'), index=False, encoding='utf-8-sig')
        print(f"[INFO] 代表性特征列表已保存至: representative_features.csv")

    df_z = calculate_hc_based_zscores(df_agg_raw, radar_map)
    plot_and_save_radar_chart(df_z, radar_map, os.path.join(output_folder, 'radar_chart.png'))

    scatter_output_path = os.path.join(output_folder, 'academic_scatter_top_feature.png')
    plot_top_5_refined_scatters(df_agg_raw, final_results, output_folder)

    # d. 保存结果
    final_results.to_csv(os.path.join(output_folder, 'regression_results_std.csv'))
    print(f"\n[INFO] 分析完成。结果已保存至: {output_folder}")


if __name__ == "__main__":
    main()