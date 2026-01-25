"""
认知状态多模态语音/语义特征分析系统 (稳健回归与敏感性分析增强版)
=========================================================================
核心功能：针对 AD/MCI/HC 三组临床数据，进行含协变量校正的特征差异分析。
统计策略：层次化决策模型 (OLS ANCOVA -> Log-ANCOVA -> RLM -> Kruskal-Wallis)。
可视化：集成增强火山图、病理指纹雷达图、交互效应图及学术标准箱线图。
"""

# --- 0. 设置与导入库 ---
import pandas as pd
import numpy as np
import re
from scipy import stats
import pingouin as pg
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import seaborn as sns
from adjustText import adjust_text
import warnings
import os
from datetime import datetime
import textwrap

# 统计建模核心库
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.tools.sm_exceptions import ConvergenceWarning

# 忽略非关键性统计警告以保持终端整洁
warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.simplefilter('ignore', ConvergenceWarning)

# --- 全局配置 ---
# 数据源路径
FILE_PATH = r'D:\Code\Project\SCI_1\第六次实验结果\clip_text_acoustic_forth.csv'

# 可视化显著性阈值
VOLCANO_P_THRESHOLD = 0.05
VOLCANO_EFFECT_SIZE_THRESHOLD = 0.15

# 学术出版级分组配色 (蓝-黄-红 视觉方案)
CLINICAL_PALETTE = {
    'HC': '#1F77B4',  # 康健对照组
    'MCI': '#FFB000',  # 轻度认知障碍
    'AD': '#C70039'  # 阿尔茨海默症
}

# 特征分类映射表：用于汇总表分类展示及可视化分组标注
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
    'Vision-Language Integration': ['CLIP score', 'AltCLIP Score']
}


# ==============================================================================
# --- 1. 数据加载与预处理模块 ---
# ==============================================================================

def format_p_scientific(p):
    """
    将 P 值转化为学术论文规范的格式。
    显著性 P < 0.001 时转换为 LaTeX 风格的科学计数法。
    """
    if pd.isna(p): return "N/A"
    if p >= 0.001:
        return f"{p:.3f}"
    else:
        # 提取底数和指数部分
        exponent = int(np.floor(np.log10(p)))
        base = p / (10 ** exponent)
        return f"{base:.2f} × 10^{{{exponent}}}"


def load_data(file_path):
    """
    循环尝试常见编码加载 CSV 数据，解决中文路径或字符编码导致的读取失败。
    """
    encodings_to_try = ['utf-8', 'gb18030', 'gbk', 'utf-8-sig']
    for encoding in encodings_to_try:
        try:
            df = pd.read_csv(file_path, encoding=encoding)
            print(f"文件加载成功！使用 '{encoding}' 编码。原始数据维度：", df.shape)
            return df
        except (UnicodeDecodeError, FileNotFoundError):
            continue
    print(f"\n错误：所有常见编码都尝试失败。请检查文件路径 '{file_path}' 是否正确。")
    return None


def aggregate_data(df_raw):
    """
    按用户 ID 聚合数据（处理同一受试者多段样本的情况）。
    定位 MoCA 评分列后的所有列作为分析特征。
    """
    print("\n--- 正在按用户ID聚合数据... ---")
    if 'MoCA' not in df_raw.columns:
        raise KeyError("数据中未找到'MoCA'列，无法确定特征列的起始位置。")

    # 特征识别逻辑：MoCA 之后的所有列均被视为声学/语义指标
    feature_cols = df_raw.columns[df_raw.columns.get_loc('MoCA') + 1:].tolist()
    id_cols = ['label', 'gender', 'age', 'education years', 'MMSE', 'MoCA']

    # 聚合逻辑：特征取均值，受试者元信息取首行
    agg_dict = {col: 'mean' for col in feature_cols if col in df_raw.columns}
    for col in id_cols:
        if col in df_raw.columns:
            agg_dict[col] = 'first'

    df_agg = df_raw.groupby('user_id').agg(agg_dict).reset_index()
    print("数据聚合完成！聚合后数据维度：", df_agg.shape)
    return df_agg, feature_cols


# ==============================================================================
# --- 2. 核心统计分析模块 (决策树策略) ---
# ==============================================================================

def check_normality_loose(data_series, p_threshold=0.001, skew_threshold=2.0, kurt_threshold=7.0):
    """
    大样本量下的正态性松弛判定。
    由于 Shapiro-Wilk 在 N>100 时极易报显著，
    本函数结合偏度(Skew < 2)和峰度(Kurtosis < 7)作为正态性的补充判定标准。
    """
    clean_data = data_series.dropna()
    if len(clean_data) < 8: return False
    try:
        _, p_shapiro = stats.shapiro(clean_data)
    except:
        p_shapiro = 0
    skew = stats.skew(clean_data)
    kurt = stats.kurtosis(clean_data)

    # 判定逻辑：Shapiro 显著性或分布形态指标在可接受范围内
    is_normal = (p_shapiro > p_threshold) or \
                (abs(skew) < skew_threshold and abs(kurt) < kurt_threshold)
    return is_normal


def run_unified_statistical_test(df, dv, between, covariates):
    """
    单指标统一统计引擎：
    1. 敏感性分析：同步计算非参数 Kruskal-Wallis。
    2. OLS ANCOVA：当满足分布假设时优先使用。
    3. Log-ANCOVA：尝试修正偏态分布。
    4. RLM (Huber's T)：针对存在显著离群值或非正态数据的稳健回归方案。
    5. KW 兜底：作为模型不收敛时的最后保底。
    """
    df_temp = df[[dv, between] + covariates].dropna()
    if len(df_temp) < 20:
        return {'method': 'Skipped', 'p_value': np.nan, 'p_kw': np.nan,
                'effect_size': np.nan, 'statistic_str': 'N/A',
                'notes': '样本量不足', 'model_type': 'None', 'feature': dv}

    # 敏感性指标：计算非参数 P 值
    try:
        kruskal = pg.kruskal(data=df_temp, dv=dv, between=between)
        p_kw = kruskal.iloc[0]['p-unc']
        stat_kw = kruskal.iloc[0]['H']
    except:
        p_kw = np.nan
        stat_kw = np.nan

    def make_result(method, p, es, stat, note, model_type):
        return {
            'method': method, 'p_value': p, 'p_kw': p_kw, 'effect_size': es,
            'statistic_str': stat, 'notes': note, 'model_type': model_type, 'feature': dv
        }

    # 处理包含空格或特殊字符的变量名以兼容 statsmodels 语法
    quoted_dv = f'Q("{dv}")'
    quoted_between = f'Q("{between}")'
    quoted_covs = [f'Q("{c}")' for c in covariates]

    # 2.1 尝试标准 OLS ANCOVA
    try:
        # 预检：是否存在特征与首个协变量的交互作用
        primary_cov = quoted_covs[0] if covariates else None
        interaction_note = ""
        if primary_cov:
            try:
                formula_int = f'{quoted_dv} ~ C({quoted_between}) * {primary_cov}'
                model_int = smf.ols(formula_int, data=df_temp).fit()
                int_term = [x for x in model_int.pvalues.index if ':' in x][0]
                if model_int.pvalues[int_term] < 0.01:
                    interaction_note = " [Interaction Detected]"
            except:
                pass

        model_ols = smf.ols(f'{quoted_dv} ~ C({quoted_between}) + {" + ".join(quoted_covs)}', data=df_temp).fit()
        residuals = model_ols.resid

        # 若残差正态且方差齐，则采用标准 ANCOVA
        if check_normality_loose(residuals):
            p_levene = pg.homoscedasticity(data=df_temp, dv=dv, group=between)['p-val'].iloc[0]
            if p_levene > 0.01:
                ancova_res = pg.ancova(data=df_temp, dv=dv, between=between, covar=covariates)
                row = ancova_res.loc[ancova_res['Source'] == between].iloc[0]
                return make_result('ANCOVA', row['p-unc'], row['pes'],
                                   f"F={row['F']:.2f}", 'Raw data clean' + interaction_note, 'OLS')
    except Exception:
        pass

    # 2.2 尝试 Log 变换 ANCOVA
    dv_log = dv + "_log"
    try:
        shift = abs(df_temp[dv].min()) + 1.1 if df_temp[dv].min() <= 0 else 0
        df_temp[dv_log] = np.log(df_temp[dv] + shift)

        model_log = smf.ols(f'Q("{dv_log}") ~ C({quoted_between}) + {" + ".join(quoted_covs)}', data=df_temp).fit()
        is_log_resid_normal = check_normality_loose(model_log.resid)
        try:
            p_levene_log = pg.homoscedasticity(data=df_temp, dv=dv_log, group=between)['p-val'].iloc[0]
        except:
            p_levene_log = 0

        if is_log_resid_normal and p_levene_log > 0.01:
            ancova_res = pg.ancova(data=df_temp, dv=dv_log, between=between, covar=covariates)
            row = ancova_res.loc[ancova_res['Source'] == between].iloc[0]
            return make_result('ANCOVA (Log)', row['p-unc'], row['pes'],
                               f"F={row['F']:.2f}", 'Log transformed & Homoscedastic' + interaction_note, 'OLS')
    except:
        pass

    # 2.3 尝试稳健回归 (Robust Linear Model)
    # 采用 Huber's T 权重函数，自动削弱离群点对模型的影响
    try:
        df_temp['dv_z'] = (df_temp[dv] - df_temp[dv].mean()) / df_temp[dv].std()
        formula_rlm = f'dv_z ~ C({quoted_between}) + {" + ".join(quoted_covs)}'
        rlm_model = smf.rlm(formula_rlm, data=df_temp, M=sm.robust.norms.HuberT()).fit()

        label_params = [x for x in rlm_model.params.index if f"C({quoted_between})" in x]
        if label_params:
            wald_test = rlm_model.f_test(label_params)
            max_beta = np.max(np.abs(rlm_model.params[label_params]))
            return make_result('Robust RLM', float(wald_test.pvalue), max_beta,
                               f"Wald={float(wald_test.fvalue):.2f}",
                               'Robust against outliers' + interaction_note, 'RLM')
    except Exception:
        pass

    # 2.4 非参数检验保底 (不校正协变量)
    eff_size_kw = stat_kw / (len(df_temp) - 1)
    return make_result('Kruskal-Wallis', p_kw, p_kw, eff_size_kw,
                       f"χ²={stat_kw:.2f}", 'Fallback (No Covariates)', 'Non-Parametric')


def run_statistical_analysis(df_safe, safe_features, safe_covariates):
    """
    全量指标分析循环。执行 FDR (BH) 校正以控制多重比较导致的假阳性。
    """
    print("\n--- 正在执行统一策略统计分析... ---")
    final_results = []
    total = len(safe_features)
    for i, feature in enumerate(safe_features):
        if i % 20 == 0: print(f"  Processing {i}/{total}...")
        result = run_unified_statistical_test(df_safe, dv=feature, between='label', covariates=safe_covariates)
        final_results.append(result)

    results_df = pd.DataFrame(final_results)
    # 对有效 P 值进行多重校正
    valid_p = results_df['p_value'].dropna()
    if not valid_p.empty:
        results_df.loc[valid_p.index, 'p_corr_fdr'] = pg.multicomp(valid_p.values, method='fdr_bh')[1]

    return results_df.sort_values(by='p_corr_fdr').reset_index(drop=True)


# ==============================================================================
# --- 3. 可视化与报告模块 ---
# ==============================================================================

def plot_interaction_effect(df_original_names, dv_original, cov_original, between,
                            main_p=None, inter_p=None, main_method="RLM", inter_method="OLS",
                            save_path=None, show_legend=False):
    """
    绘制交互作用图：展示特征在不同年龄/受教育年限下的趋势。
    修改点：
    1. 边框改为完整长方形。
    2. 大幅调大 P 值的展示字体。
    """
    if not pd.api.types.is_numeric_dtype(df_original_names[dv_original]): return

    def format_p_sci(p_val):
        """科学计数法格式化"""
        if pd.isna(p_val): return "N/A"
        if p_val < 0.001:
            formatted = "{:.1e}".format(p_val)
            base, expo = formatted.split('e')
            return f"${base} \\times 10^{{{int(expo)}}}$"
        else:
            return f"{p_val:.3f}"

    def format_label(s):
        """格式化标签名称用于图表展示"""
        if 'AltCLIP' in s: return 'AltCLIP Score'
        if 'mfcc' in s.lower(): return s.replace('mfcc', 'MFCC').replace('_', ' ')
        return s.replace('_', ' ').title()

    x_label = format_label(cov_original)
    y_label = format_label(dv_original)

    sns.set_style("ticks")
    # 增加 font_scale 基础比例
    with sns.plotting_context("notebook", font_scale=1.5):
        g = sns.lmplot(
            data=df_original_names, x=cov_original, y=dv_original, hue=between,
            palette=CLINICAL_PALETTE, hue_order=['HC', 'MCI', 'AD'],
            height=8, aspect=1.2, ci=None, lowess=True,
            legend=False, scatter=False,
            line_kws={'linewidth': 5.0, 'alpha': 0.9}
        )

    ax = g.axes.flatten()[0]

    # --- 修改点 1：设置为完整的长方形边框 ---
    sns.despine(ax=ax, top=False, right=False, left=False, bottom=False)
    for spine in ax.spines.values():
        spine.set_linewidth(2.0)  # 边框线条加粗
        spine.set_edgecolor('#222222')

    # --- 修改点 2：调大 P 值字体 ---
    # 增加统计信息的文本大小，并稍微降低 y 轴偏移量 (1.02) 让它贴近顶框
    stats_text = (
        f"{main_method}, $P$ = {format_p_sci(main_p)}\n"
        f"{inter_method}, $P_{{interaction}}$ = {format_p_sci(inter_p)}"
    )

    ax.text(0.5, 1.02, stats_text,
            transform=ax.transAxes,
            fontsize=26,  # 这里大幅调大了字体 (原先是 18)
            ha='center',
            va='bottom',
            fontname='DejaVu Sans',
            bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=3))

    # 坐标轴标签字号也相应保持高清晰度
    ax.set_xlabel(x_label, fontsize=28, weight='bold', labelpad=15)
    ax.set_ylabel(y_label, fontsize=28, weight='bold', labelpad=15)
    ax.tick_params(axis='both', which='major', labelsize=20, width=2, length=8)

    if show_legend:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.98, 0.98),
                  fontsize=22, frameon=True, framealpha=0.8)

    plt.tight_layout()

    if save_path:
        fig = g.fig  # 明确获取 figure 对象
        fig.savefig(save_path, dpi=300, bbox_inches='tight')  # 保存 PNG

        pdf_path = save_path.replace('.png', '.pdf')
        fig.savefig(pdf_path, dpi=300, bbox_inches='tight', format='pdf')  # 保存 PDF

    plt.close(g.fig)  # 最后关闭 figure


def plot_volcano(df_original_names, results_df_original_names, save_path=None):
    """
    高性能火山图：
    - X 轴：AD vs HC 的标准化均值差异幅度。
    - Y 轴：校正后的 -log10(P)。
    - 点大小：复合重要性指标。
    - 策略：通过扩大 X 轴范围并利用 adjust_text 解决大字号下的标签重叠问题。
    """
    Y_AXIS_UPPER_LIMIT = 100
    SMART_LABEL_MODE = True
    POINT_SIZE_RANGE = (150, 1800)

    # 字体配置适配高分辨率论文插图
    FONT_SIZES = {
        'title': 52,
        'label': 44,
        'tick': 36,
        'legend': 34,
        'text_annotation': 34
    }

    print("\n--- 正在生成火山图... ---")

    # 计算 AD 与 HC 之间的标准化差异 (Effect Size)
    df_scaled = df_original_names.copy()
    feature_cols = results_df_original_names['feature'].unique()

    mean_diffs = {}
    for col in feature_cols:
        if col in df_scaled.columns and pd.api.types.is_numeric_dtype(df_scaled[col]):
            m_ad = df_scaled[df_scaled['label'] == 'AD'][col].mean()
            m_hc = df_scaled[df_scaled['label'] == 'HC'][col].mean()
            std_all = df_scaled[col].std()
            mean_diffs[col] = (m_ad - m_hc) / std_all if std_all > 0 else 0

    plot_data = results_df_original_names.copy()
    plot_data['mean_difference_AD_vs_HC'] = plot_data['feature'].map(mean_diffs)
    plot_data['neg_log10_p_val'] = -np.log10(plot_data['p_corr_fdr'].astype(float).replace(0, 1e-300))
    plot_data.dropna(subset=['p_corr_fdr', 'mean_difference_AD_vs_HC'], inplace=True)
    plot_data = plot_data[plot_data['neg_log10_p_val'] <= Y_AXIS_UPPER_LIMIT]

    if plot_data.empty: return

    # 基于效应量平方映射点的大小
    plot_data['base_size'] = np.power(abs(plot_data['mean_difference_AD_vs_HC']), 2.0)
    scaler = MinMaxScaler(feature_range=POINT_SIZE_RANGE)
    plot_data['base_size'] = plot_data['base_size'].fillna(0)
    plot_data['point_size'] = scaler.fit_transform(plot_data[['base_size']]).flatten()

    # 筛选显著点集
    significant_data = plot_data[
        (plot_data['p_corr_fdr'] < VOLCANO_P_THRESHOLD) &
        (abs(plot_data['mean_difference_AD_vs_HC']) > VOLCANO_EFFECT_SIZE_THRESHOLD)
        ].copy()

    significant_data['status'] = np.where(significant_data['mean_difference_AD_vs_HC'] > 0,
                                          'Higher in AD', 'Lower in AD')

    def refine_model_label(row):
        if 'Log' in row['method']: return 'Log_OLS'
        return row['model_type']

    significant_data['plot_model'] = significant_data.apply(refine_model_label, axis=1)

    # 绘图：设置超宽画布
    fig, ax = plt.subplots(figsize=(32, 20))
    sns.set_style("ticks")

    # 绘制非显著点背景
    non_sig = plot_data[~plot_data.index.isin(significant_data.index)]
    if not non_sig.empty:
        sns.scatterplot(data=non_sig, x='mean_difference_AD_vs_HC', y='neg_log10_p_val',
                        color='lightgray', alpha=0.3, s=100, marker='.', ax=ax, linewidth=0, legend=False)

    markers = {'OLS': 'o', 'Log_OLS': 's', 'RLM': 'o', 'Non-Parametric': '^'}

    # 绘制显著点图层
    if not significant_data.empty:
        sns.scatterplot(data=significant_data, x='mean_difference_AD_vs_HC', y='neg_log10_p_val',
                        hue='status', style='plot_model', markers=markers,
                        size='point_size', sizes=POINT_SIZE_RANGE,
                        palette={'Higher in AD': '#d62728', 'Lower in AD': '#1f77b4'},
                        alpha=0.85, edgecolor='k', linewidth=2.0, ax=ax)

    # 轴限设置：扩大左右两翼空间供标签展示
    ax.set_ylim(bottom=-0.05)
    max_x = max(abs(plot_data['mean_difference_AD_vs_HC'].min()), abs(plot_data['mean_difference_AD_vs_HC'].max()))
    limit_x = max_x * 1.6
    ax.set_xlim(-limit_x, limit_x)

    # 绘制阈值虚线
    ax.axhline(y=-np.log10(VOLCANO_P_THRESHOLD), color='gray', linestyle='--', linewidth=3, alpha=0.6)
    ax.axvline(x=VOLCANO_EFFECT_SIZE_THRESHOLD, color='gray', linestyle='--', linewidth=3, alpha=0.6)
    ax.axvline(x=-VOLCANO_EFFECT_SIZE_THRESHOLD, color='gray', linestyle='--', linewidth=3, alpha=0.6)

    # 智能标签逻辑：按特征组选取每组最重要的 1-2 个指标进行标注
    texts = []
    features_to_label = pd.DataFrame()

    if SMART_LABEL_MODE:
        feat_to_group = {}
        for f in significant_data['feature']:
            assigned = False
            for grp, kws in FEATURE_GROUPS.items():
                if any(kw in f for kw in kws):
                    feat_to_group[f] = grp
                    assigned = True
                    break
            if not assigned: feat_to_group[f] = 'Other'
        significant_data['group_temp'] = significant_data['feature'].map(feat_to_group)

        for grp_name, grp_df in significant_data.groupby('group_temp'):
            top_n = 2 if 'Semantic' in grp_name or 'Syntactic' in grp_name else 1
            grp_df['abs_effect'] = grp_df['mean_difference_AD_vs_HC'].abs()
            top_in_group = grp_df.nlargest(top_n, 'abs_effect')
            features_to_label = pd.concat([features_to_label, top_in_group])
    else:
        features_to_label = significant_data.nlargest(15, 'base_size')

    # 学术化特征名缩写映射，减小文本宽度
    rename_map = {
        'semantic_info_unit_count': 'Sem. Info Units',
        'semantic_idea_density': 'Sem. Idea Density',
        'filled_pause': 'Filled Pauses',
        'silence_percentage': 'Silence %',
        'avg_cosine_distance': 'Avg. Cosine Dist',
        'noun_to_verb_ratio': 'Noun/Verb Ratio',
        'content_to_function_ratio': 'Content/Func Ratio',
        'task_relevant_content_ratio': 'Task Relevance',
        'mean_dependency_distance': 'Mean Dep. Dist'
    }

    for _, row in features_to_label.iterrows():
        orig_name = row['feature']
        display_name = rename_map.get(orig_name, orig_name)

        if 'mfcc' in display_name.lower():
            parts = display_name.split('_')
            num = [p for p in parts if p.isdigit()]
            num_str = num[0] if num else ""
            display_name = f"MFCC-{num_str} (μ)" if 'mean' in display_name else f"MFCC-{num_str}"

        texts.append(plt.text(row['mean_difference_AD_vs_HC'], row['neg_log10_p_val'],
                              display_name, fontsize=FONT_SIZES['text_annotation'],
                              weight='bold', color='#222222'))

    if texts:
        # 使用物理模拟算法自动排布文本标签
        adjust_text(texts,
                    arrowprops=dict(arrowstyle='-', color='black', lw=2.5, alpha=0.7),
                    expand_points=(1.8, 1.8),
                    expand_text=(1.2, 1.2),
                    force_text=(1.0, 1.0),
                    force_points=(0.5, 0.8),
                    lim=2000,
                    ax=ax)

    # 装饰与说明
    ax.set_title('Volcano Plot: Significant Biomarkers', fontsize=FONT_SIZES['title'], weight='bold', pad=45)
    ax.set_xlabel('Effect Size (Std. Mean Difference: AD - HC)', fontsize=FONT_SIZES['label'], weight='bold',
                  labelpad=30)
    ax.set_ylabel('-log10 (Adjusted P-value)', fontsize=FONT_SIZES['label'], weight='bold', labelpad=30)
    ax.tick_params(axis='both', which='major', labelsize=FONT_SIZES['tick'], width=4, length=12)

    # 优化图例
    handles, labels = ax.get_legend_handles_labels()
    new_h, new_l = [], []
    keep_labels = ['Higher in AD', 'Lower in AD', 'OLS', 'RLM']
    for h, l in zip(handles, labels):
        if l in keep_labels:
            if hasattr(h, 'set_sizes'):
                h.set_sizes([500])
            elif hasattr(h, 'set_markersize'):
                h.set_markersize(28)
            new_h.append(h)
            new_l.append(l)

    if new_h:
        ax.legend(new_h, new_l, loc='upper left', bbox_to_anchor=(1.01, 1),
                  frameon=False, fontsize=FONT_SIZES['legend'], labelspacing=1.8, borderpad=1.5)

    plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def find_representative_features_from_significant(significant_df, feature_groups):
    """从每一类显著特征中选出效应量最大的指标作为该类的代表性特征"""
    representative_map = {}
    feature_to_group = {}
    for feat in significant_df['feature']:
        found = False
        for grp, kws in feature_groups.items():
            if any(kw in feat for kw in kws):
                feature_to_group[feat] = grp
                found = True
                break
        if not found: feature_to_group[feat] = 'Other'

    for group_name in feature_groups.keys():
        group_df = significant_df[significant_df['feature'].map(feature_to_group) == group_name].copy()
        if not group_df.empty:
            group_df['abs_effect_size'] = group_df['effect_size'].abs()
            best_feat = group_df.sort_values('abs_effect_size', ascending=False).iloc[0]['feature']
            representative_map[group_name] = best_feat
    return representative_map


def calculate_hc_based_zscores(df, representative_map):
    """基于健康对照组(HC)的均值和标准差计算 Z-score，用于雷达图对齐基准"""
    df_z = df.copy()
    hc_df = df[df['label'] == 'HC']
    for grp, feat in representative_map.items():
        mean_hc = hc_df[feat].mean()
        std_hc = hc_df[feat].std()
        val = (df[feat] - mean_hc) / std_hc if std_hc > 0 else 0
        df_z[f"{feat}_z"] = val
    return df_z


def plot_radar_chart(df_z, representative_map, save_path=None):
    """绘制病理指纹雷达图：同步全局临床配色方案"""
    print("\n--- 正在绘制雷达图 (同步配色)... ---")
    raw_labels = list(representative_map.keys())
    if not raw_labels: return
    labels = [textwrap.fill(l, width=12) for l in raw_labels]
    feats_z = [f"{v}_z" for v in representative_map.values()]
    group_means = df_z.groupby('label')[feats_z].mean()

    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(16, 16), subplot_kw=dict(polar=True))

    for group in ['HC', 'MCI', 'AD']:
        if group in group_means.index:
            values = group_means.loc[group].tolist()
            values += values[:1]
            ax.plot(angles, values, color=CLINICAL_PALETTE[group], linewidth=6, label=group)
            ax.fill(angles, values, color=CLINICAL_PALETTE[group], alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=28, weight='bold', color='#333333')
    ax.tick_params(axis='x', pad=40)
    ax.set_title('Pathological Fingerprint (Radar)', size=45, weight='bold', y=1.1)
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=28, frameon=False)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close(fig)


def plot_representative_boxplots(df, representative_map, output_folder, posthoc_df=None):
    """
    极度压缩版：将显著性星号标注空间再压缩50%，仅保留极窄的顶部留白。
    """
    print("\n--- 正在生成代表性特征图 (极简紧凑标注)... ---")
    boxplot_dir = os.path.join(output_folder, 'representative_boxplots')
    if not os.path.exists(boxplot_dir): os.makedirs(boxplot_dir)

    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['pdf.fonttype'] = 42
    sns.set_style("ticks")

    def get_star(p):
        if p < 0.001:
            return "***"
        elif p < 0.01:
            return "**"
        elif p < 0.05:
            return "*"
        return None

    for grp_name, feat in representative_map.items():
        # 组内异常值清洗
        cleaned_data_list = []
        for label in ['HC', 'MCI', 'AD']:
            group_series = df[df['label'] == label][feat].dropna()
            if len(group_series) > 4:
                Q1 = group_series.quantile(0.25);
                Q3 = group_series.quantile(0.75)
                IQR = Q3 - Q1
                lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
                group_series = group_series[(group_series >= lower) & (group_series <= upper)]
            cleaned_data_list.append(pd.DataFrame({'label': label, feat: group_series}))
        df_plot = pd.concat(cleaned_data_list)

        fig, ax = plt.subplots(figsize=(5.5, 7))

        # 绘图
        sns.violinplot(data=df_plot, x='label', y=feat, order=['HC', 'MCI', 'AD'],
                       palette=CLINICAL_PALETTE, ax=ax, alpha=0.15, inner=None, cut=0, scale='width')
        sns.boxplot(data=df_plot, x='label', y=feat, order=['HC', 'MCI', 'AD'],
                    palette=CLINICAL_PALETTE, ax=ax, width=0.15, linewidth=1.8,
                    showcaps=True, showfliers=False, zorder=10)

        # --- 极度压缩显著性标注空间 ---
        data_max = df_plot[feat].max()
        data_min = df_plot[feat].min()
        data_range = data_max - data_min if data_max != data_min else 1

        # 预留空间从 35% 压缩至 15%
        ax.set_ylim(data_min - data_range * 0.05, data_max + data_range * 0.15)

        if posthoc_df is not None:
            feat_results = posthoc_df[posthoc_df['feature'] == feat]
            if not feat_results.empty:
                res = feat_results.iloc[0]
                comparisons = [('HC', 'MCI', 0, 1), ('MCI', 'AD', 1, 2), ('HC', 'AD', 0, 2)]

                # 再次减半步长
                start_y = data_max + data_range * 0.01
                line_step = data_range * 0.04  # 压缩至 4%
                tick_height = data_range * 0.01  # 压缩至 1%

                significant_count = 0
                for g1, g2, x1, x2 in comparisons:
                    p_val = res.get(f'p_{g1}_vs_{g2}', 1.0)
                    star = get_star(p_val)
                    if star:
                        y = start_y + (significant_count * line_step)
                        ax.plot([x1, x1, x2, x2], [y, y + tick_height, y + tick_height, y],
                                lw=1.0, color='#333333')
                        ax.text((x1 + x2) * 0.5, y, star, ha='center', va='bottom',
                                color='black', fontsize=12, weight='bold')
                        significant_count += 1

        # 封闭长方形边框
        sns.despine(ax=ax, top=False, right=False, left=False, bottom=False)
        for spine in ax.spines.values():
            spine.set_linewidth(1.5)
            spine.set_edgecolor('#222222')

        ax.set_title(grp_name.replace('\n', ' '), fontsize=18, weight='bold', pad=10)
        ax.set_ylabel('Measured Value', fontsize=14, labelpad=5)
        ax.set_xlabel('', fontsize=16)
        ax.tick_params(axis='both', which='major', labelsize=12)

        safe_filename = re.sub(r'[^A-Za-z0-9_]', '_', grp_name)
        plt.tight_layout()
        plt.savefig(os.path.join(boxplot_dir, f'Ultra_Compact_{safe_filename}.png'), dpi=400, bbox_inches='tight')
        plt.savefig(os.path.join(boxplot_dir, f'Ultra_Compact_{safe_filename}.pdf'), bbox_inches='tight')
        plt.close(fig)


# ==============================================================================
# --- 4. 辅助函数 (Post-hoc & Summary) ---
# ==============================================================================

def get_adjusted_pairwise_p_value(df, dv, group_col, covariates, group_a, group_b, use_rlm=False):
    """执行包含协变量校正的两两比较，返回未经多重校正的原始 P 值"""
    sub_df = df[df[group_col].isin([group_a, group_b])].copy()
    quoted_dv = f'Q("{dv}")'
    quoted_covs = [f'Q("{c}")' for c in covariates]
    formula = f'{quoted_dv} ~ C({group_col}, Treatment(reference="{group_a}")) + {" + ".join(quoted_covs)}'
    try:
        model = smf.rlm(formula, data=sub_df, M=sm.robust.norms.HuberT()).fit() if use_rlm else smf.ols(formula,
                                                                                                        data=sub_df).fit()
        term_name = [x for x in model.pvalues.index if group_b in x and group_col in x]
        return model.pvalues[term_name[0]] if term_name else np.nan
    except Exception:
        return np.nan


def run_posthoc_analysis(df_safe, significant_df_safe, covariates):
    """事后检验主流程：对显著特征执行三组间两两对比并进行 Holm 校正"""
    if significant_df_safe.empty: return None
    posthoc_results = []
    pairs = [('HC', 'MCI'), ('MCI', 'AD'), ('HC', 'AD')]
    print(f"\n--- 正在进行事后检验 (Covariate Adjusted) ---")

    for i, (_, row) in enumerate(significant_df_safe.iterrows()):
        feature = row['feature']
        model_type = row.get('model_type', 'OLS')
        res_dict = {'feature': feature}
        use_rlm, use_nonparam = (model_type == 'RLM'), (model_type == 'Non-Parametric')

        for g1, g2 in pairs:
            col_name = f'p_{g1}_vs_{g2}'
            if use_nonparam:
                try:
                    u_res = pg.mwu(df_safe[df_safe['label'] == g1][feature], df_safe[df_safe['label'] == g2][feature])
                    p_raw = u_res['p-val'].iloc[0]
                except:
                    p_raw = np.nan
            else:
                p_raw = get_adjusted_pairwise_p_value(df_safe, feature, 'label', covariates, g1, g2, use_rlm=use_rlm)
            res_dict[col_name] = p_raw
        posthoc_results.append(res_dict)

    df_posthoc = pd.DataFrame(posthoc_results)
    p_cols = [c for c in df_posthoc.columns if c.startswith('p_')]
    for idx, row in df_posthoc.iterrows():
        p_vals = row[p_cols].values.astype(float)
        mask = ~np.isnan(p_vals)
        if np.sum(mask) > 0:
            df_posthoc.loc[idx, np.array(p_cols)[mask]] = pg.multicomp(p_vals[mask], method='holm')[1]
    return df_posthoc


def create_academic_summary_table(results_df_safe, df_safe, safe_to_original_map, posthoc_df_safe=None):
    """生成包含显著性字母标注(ᵃ, ᵇ, ᶜ)的最终统计表"""
    print("\n--- 正在生成学术综合统计表 ---")
    table_data = []

    def get_category(feat_name):
        for grp, kws in FEATURE_GROUPS.items():
            if any(kw in feat_name for kw in kws): return grp
        return 'Other'

    def get_letters(feat_safe):
        """基于事后检验 P 值计算各组差异的上标字母"""
        if posthoc_df_safe is None or feat_safe not in posthoc_df_safe['feature'].values: return "", "", ""
        row = posthoc_df_safe[posthoc_df_safe['feature'] == feat_safe].iloc[0]
        p_hc_mci, p_mci_ad, p_hc_ad = row.get('p_HC_vs_MCI', 1.0), row.get('p_MCI_vs_AD', 1.0), row.get('p_HC_vs_AD',
                                                                                                        1.0)

        hc_set, mci_set, ad_set = {'a'}, set(), set()
        if p_hc_mci >= 0.05:
            mci_set.add('a')
        else:
            mci_set.add('b')
        is_diff_hc, is_diff_mci = (p_hc_ad < 0.05), (p_mci_ad < 0.05)
        if not is_diff_hc: ad_set.add('a')
        if not is_diff_mci: ad_set.update(mci_set)
        if is_diff_hc and is_diff_mci:
            if 'b' in mci_set:
                ad_set.add('c')
            else:
                ad_set.add('b')

        # 转换为学术上标
        f = lambda s: "".join(sorted(list(s))).translate(str.maketrans("abc", "ᵃᵇᶜ"))
        return f(hc_set), f(mci_set), f(ad_set)

    for _, row in results_df_safe.iterrows():
        feat_safe = row['feature']
        feat_orig = safe_to_original_map.get(feat_safe, feat_safe)
        desc = df_safe.groupby('label')[feat_safe].agg(['mean', 'std'])
        let_hc, let_mci, let_ad = get_letters(feat_safe)

        p_val = row['p_value']
        p_str = "**<.001**" if p_val < 0.001 else (f"**{p_val:.3f}**" if p_val < 0.05 else f"{p_val:.3f}")
        es_val, method = row['effect_size'], row['method']
        es_label = "η²" if "ANCOVA" in method else ("β" if "RLM" in method else "ε²")

        table_data.append({
            'Feature Category': get_category(feat_orig),
            'Feature': feat_orig,
            'Method': method,
            'HC': f"{desc.loc['HC', 'mean']:.2f}±{desc.loc['HC', 'std']:.2f} {let_hc}",
            'MCI': f"{desc.loc['MCI', 'mean']:.2f}±{desc.loc['MCI', 'std']:.2f} {let_mci}",
            'AD': f"{desc.loc['AD', 'mean']:.2f}±{desc.loc['AD', 'std']:.2f} {let_ad}",
            'Statistic': row['statistic_str'],
            'P-value (Adj)': p_str,
            'P-value (KW)': format_p_scientific(row.get('p_kw', np.nan)),
            'Effect Size': f"{es_val:.2f} ({es_label})" if pd.notna(es_val) else "-"
        })

    df_table = pd.DataFrame(table_data)
    df_table.sort_values(by=['Feature Category', 'Feature'], inplace=True)
    return df_table


# ==============================================================================
# --- 5. 主执行流程 ---
# ==============================================================================
def main():
    # ==========================================
    # 5.1 数据加载与预处理
    # ==========================================
    df_raw = load_data(FILE_PATH)
    if df_raw is None:
        print("错误：无法加载数据，请检查路径。")
        return

    df_agg, original_feature_columns = aggregate_data(df_raw)
    df_analysis = df_agg.copy()

    # 性别变量转哑变量
    if 'gender' in df_analysis.columns:
        df_analysis = pd.get_dummies(df_analysis, columns=['gender'], drop_first=True, dtype=float)

    # 安全命名处理：防止 statsmodels 报错
    original_columns = df_analysis.columns.tolist()
    safe_columns = [re.sub(r'[^A-Za-z0-9_]', '_', str(col)) for col in original_columns]
    safe_to_original_map = dict(zip(safe_columns, original_columns))
    df_analysis.columns = safe_columns

    # ==========================================
    # 5.2 确定协变量 (Covariates)
    # ==========================================
    gender_dummy_cols = [c for c in safe_columns if c.startswith('gender_')]
    # 自动识别年龄和受教育年限，去重处理
    potential_covs = ['age', 'education_years', 'education years']
    covariates = list(set([c for c in safe_columns if any(p.replace(' ', '_') == c for p in potential_covs)]))
    covariates += gender_dummy_cols

    # ==========================================
    # 5.3 确定待分析特征
    # ==========================================
    exclude_cols = ['user_id', 'label', 'MMSE', 'MoCA'] + covariates
    safe_feature_columns = [c for c in df_analysis.columns if c not in exclude_cols]

    # ==========================================
    # 5.4 执行全局统计分析
    # ==========================================
    results_df_safe = run_statistical_analysis(df_analysis, safe_feature_columns, covariates)

    # ==========================================
    # 5.5 创建输出目录
    # ==========================================
    base_output_folder = r'D:\Code\Project\SCI_1\Basic Information\For Picture P value analysis_results'
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    output_folder = os.path.join(base_output_folder, timestamp)
    if not os.path.exists(output_folder): os.makedirs(output_folder)

    # ==========================================
    # 5.6 火山图 (Volcano Plot)
    # ==========================================
    results_df_final = results_df_safe.copy()
    results_df_final['feature'] = results_df_safe['feature'].map(safe_to_original_map)
    plot_volcano(df_agg, results_df_final, save_path=os.path.join(output_folder, 'volcano_plot.png'))
    plot_volcano(df_agg, results_df_final, save_path=os.path.join(output_folder, 'volcano_plot.pdf'))

    # ==========================================
    # 5.7 事后检验与代表性特征绘图
    # ==========================================
    significant_df_safe = results_df_safe.dropna(subset=['p_corr_fdr'])[
        results_df_safe['p_corr_fdr'] < VOLCANO_P_THRESHOLD].copy()

    # 执行两两比较 (Post-hoc)
    posthoc_df_safe = run_posthoc_analysis(df_analysis, significant_df_safe, covariates)

    if not significant_df_safe.empty:
        significant_df_final = significant_df_safe.copy()
        significant_df_final['feature'] = significant_df_safe['feature'].map(safe_to_original_map)

        rep_map_safe = find_representative_features_from_significant(significant_df_final, FEATURE_GROUPS)

        if rep_map_safe:
            rep_map_orig = {grp: safe_to_original_map.get(f, f) for grp, f in rep_map_safe.items()}

            # 雷达图 (Pathological Fingerprint)
            df_z = calculate_hc_based_zscores(df_agg, rep_map_orig)
            plot_radar_chart(df_z, rep_map_orig, save_path=os.path.join(output_folder, 'radar_plot.png'))

            # 极紧凑箱线图 (星号标注版)
            posthoc_for_plotting = posthoc_df_safe.copy()
            posthoc_for_plotting['feature'] = posthoc_df_safe['feature'].map(safe_to_original_map)
            plot_representative_boxplots(df_agg, rep_map_orig, output_folder, posthoc_df=posthoc_for_plotting)

            # 保存清单
            pd.Series(rep_map_orig).to_csv(os.path.join(output_folder, 'representative_features_list.csv'))

    # ==========================================
    # 5.8 交互效应探索 - 添加双显著筛选（主效应 FDR p < 0.05 且 交互 p < 0.05）
    # ==========================================
    print("\n[INFO] 正在筛选并生成双显著交互效应图 (主效应FDR p < 0.05 且 交互 p < 0.05)...")

    interaction_candidates = results_df_safe[
        results_df_safe['p_corr_fdr'] < VOLCANO_P_THRESHOLD
    ].copy()

    if interaction_candidates.empty:
        print("没有FDR校正后显著的特征，跳过交互效应图生成。")
    else:
        inter_folder = os.path.join(output_folder, 'interaction_plots_double_significant')
        os.makedirs(inter_folder, exist_ok=True)

        itx_stats_list = []
        double_significant_count = 0
        double_significant_features = []

        for _, row in interaction_candidates.iterrows():
            f_safe = row['feature']
            f_orig = safe_to_original_map.get(f_safe, f_safe)
            main_p = row['p_value']
            main_p_fdr = row['p_corr_fdr']
            main_method = "RLM" if "RLM" in str(row['method']) else "OLS"

            # 只对主效应FDR显著的继续处理
            if main_p_fdr >= VOLCANO_P_THRESHOLD:
                continue

            for cov_name in ['age', 'education years', 'education_years']:
                if cov_name not in df_agg.columns:
                    continue

                try:
                    formula = f'Q("{f_orig}") ~ C(label) * Q("{cov_name}")'
                    model_itx = smf.ols(formula, data=df_agg).fit()
                    anova_itx = sm.stats.anova_lm(model_itx, typ=2)
                    itx_term = [k for k in anova_itx.index if ':' in k]
                    p_itx = anova_itx.loc[itx_term[0], 'PR(>F)'] if itx_term else np.nan
                except Exception as e:
                    print(f"交互模型失败: {f_orig} × {cov_name} → {e}")
                    p_itx = np.nan

                # 记录所有结果（无论是否双显著）
                itx_stats_list.append({
                    'Feature': f_orig,
                    'Covariate': cov_name,
                    'Main_Effect_FDR_P': main_p_fdr,
                    'Main_Effect_Raw_P': main_p,
                    'Interaction_P': p_itx,
                    'Main_Method': main_method
                })

                # 双显著判断：主效应 FDR < 0.05 且 交互 P < 0.05
                if pd.notna(p_itx) and p_itx < 0.05:
                    double_significant_count += 1
                    double_significant_features.append(
                        f"{f_orig} × {cov_name} (交互P={p_itx:.4f}, 主效应FDR P={main_p_fdr:.4f})"
                    )

                    # 只在双显著时生成图
                    plot_interaction_effect(
                        df_agg,
                        f_orig,
                        cov_name,
                        'label',
                        main_p=main_p,
                        inter_p=p_itx,
                        main_method=main_method,
                        inter_method="OLS",
                        save_path=os.path.join(
                            inter_folder,
                            f"DOUBLE_SIG_{f_safe}_{cov_name.replace(' ', '_')}.png"
                        ),
                        show_legend=("content_to_function_ratio" in f_orig)
                    )

        # 输出统计信息
        print(f"\n双显著交互特征数量（主效应FDR p<0.05 且 交互 p<0.05）：{double_significant_count}")
        if double_significant_count > 0:
            print("清单如下：")
            for item in double_significant_features:
                print(f"  - {item}")
        else:
            print("没有找到双显著的特征×协变量组合。")

        # 保存所有交互计算结果（包括不显著的），方便查看
        if itx_stats_list:
            itx_df = pd.DataFrame(itx_stats_list)
            itx_df = itx_df.sort_values('Interaction_P')
            itx_df.to_csv(
                os.path.join(inter_folder, 'all_interaction_results_sorted.csv'),
                index=False,
                encoding='utf-8-sig'
            )
            print(f"所有交互结果已保存至：{os.path.join(inter_folder, 'all_interaction_results_sorted.csv')}")


    # ==========================================
    # 5.9 生成多格式报告
    # ==========================================
    # 保存详细事后检验报告
    if posthoc_df_safe is not None:
        posthoc_final = posthoc_df_safe.copy()
        posthoc_final['feature'] = posthoc_df_safe['feature'].map(safe_to_original_map)
        posthoc_final.to_csv(os.path.join(output_folder, 'posthoc_detailed_report.csv'), index=False,
                             encoding='utf-8-sig')

    # 生成学术汇总表 (带字母标注)
    academic_df = create_academic_summary_table(results_df_safe, df_analysis, safe_to_original_map, posthoc_df_safe)
    if not academic_df.empty:
        academic_df.to_csv(os.path.join(output_folder, 'academic_summary_table.csv'), index=False, encoding='utf-8-sig')

        # 找回：Markdown 简报生成
        try:
            md_lines = ["# Clinical Statistical Analysis Summary\n", f"Generated at: {timestamp}\n"]
            for cat, sub_df in academic_df.groupby('Feature Category'):
                md_lines.append(f"## {cat}")
                md_lines.append(sub_df.drop(columns='Feature Category').to_markdown(index=False) + "\n")
            with open(os.path.join(output_folder, 'academic_summary_preview.md'), 'w', encoding='utf-8') as f:
                f.write("\n".join(md_lines))
        except:
            pass  # 防止未安装 tabulate 导致 md 生成失败

    # 保存全量运行日志
    results_df_final.to_csv(os.path.join(output_folder, 'full_analysis_log.csv'), index=False, encoding='utf-8-sig')

    print(f"\n--- 所有分析模块已成功执行！ ---")
    print(f"完整报告已保存至: {output_folder}")


if __name__ == "__main__":
    main()