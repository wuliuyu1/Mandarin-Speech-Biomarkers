"""
================================================================================
脚本名称: AD/MCI/HC 语音文本特征提取系统 (优化版)
功能描述:
    针对阿尔茨海默症(AD)研究，从转录文本中提取多模态语言特征。
    本脚本不计算单个具体词汇的频率(避免稀疏性)，而是计算“任务相关内容密度”聚合指标，
    适合后续对多任务数据进行平均值分析。

输入数据:
    1. 文本文件 (.txt): 按类别(AD/MCI/HC) -> 用户ID 分类存储。
    2. 话语标记词典 (Discourse Markers).
    3. 信息单元列表 (Information Units).

输出结果:
    CSV文件，包含以下几大类特征 (共约 60-80 维):

    [1. 流畅性特征 (Fluency)]
        - filled_pause_ratio: 填充词(嗯/呃/这个/那个)占比，反映找词困难。
        - word_fragment_ratio: 词语碎片(重复/口吃)占比，反映语流中断。

    [2. 词汇丰富度 (Lexical Richness)]
        - ttr: Type-Token Ratio (词汇多样性)。
        - brunet_w: Brunet指数 (不受长度影响的丰富度，越低越好)。
        - honore_h: Honore统计量 (侧重于一次性词汇的使用)。

    [3. 句法复杂度 (Syntactic Complexity)]
        - dependency_mean/max_height: 依存句法树高度 (句子结构深度)。
        - mean_dependency_distance: 平均依存距离 (反映工作记忆负荷)。
        - constituency_...: 成分句法树高度及其统计值 (std, median)。
        - deprel_ratio_...: 特定依存关系(主语/宾语/修饰语)的密度。

    [4. 词性与语义 (POS & Semantics)]
        - pos_ratio_...: 名词/动词/代词等词性占比。
        - pronoun_to_noun_ratio: 代词/名词比 (AD患者常代词增多)。
        - content_to_function_ratio: 实词/虚词比 (语义密度)。
        - task_relevant_content_ratio: **核心特征**，当前文本中命中任务核心词汇的比例。

    [5. 语篇特征 (Discourse)]
        - avg_cosine_distance: 句子间的语义跳跃度。
        - marker_ratio_...: 特定话语标记的使用频率。

================================================================================
"""

import os
import re
import math
import torch
import jieba
import stanza
import numpy as np
import pandas as pd
from collections import Counter
from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_distances

# ==============================================================================
# 1. 全局配置 (CONFIGURATION)
# ==============================================================================

# 路径配置 (请确保修改为你的实际路径)
BASE_DIR = r"D:\Code\Project\SCI_1"
TEXT_DIR = os.path.join(BASE_DIR, "Text", "zzy")
MARKER_DIR = os.path.join(BASE_DIR, "Feature extraction", "Discourse_markers", "five_markers")
OUTPUT_CSV_PATH = os.path.join(BASE_DIR, "features_semantics_first.csv")
INFO_UNITS_FILE = Path(
    BASE_DIR) / "Feature extraction" / "Semantic Ides Density" / "four_markers" / "The total number of information units.txt"

# 实验类别
CLASSES = ["AD", "MCI", "HC"]

# 任务专属核心词汇表 (用于计算 Task Relevance Ratio)
# 这些词汇将被注册到分词器，确保不被切碎
TASK_VOCAB_MAP = {
    'task_1': {'蛋糕', '洗碗', '盘子', '水龙头', '水池', '柜子', '溢出', '小女孩', '摔倒', '卫生'},
    'task_2': {'放风筝', '钓鱼', '河边', '帆船', '小狗', '饮料', '野外', '海边', '休闲', '旅游','看书','放鹞子',''},
    'task_3': {'马路', '救护车', '交通事故', '红绿灯', '车祸', '交警', '斑马线', '车', '围观', '现场'}
}

# 中文填充词/犹豫词 (扩展列表)
CHINESE_FILLED_PAUSES = {
    '嗯', '呃', '啊', '哦', '啦', '诶', '幺',
    '算算', '好像', '这边', '讲讲', '猜猜', '两点', '二点', '是吧', '对吗', '好了', '对吧', '啊啦',
    '是不是', '对不对', '看不懂', '不知道', '看不出来',
    '看不出来了', '这个', '那个', '就是', '然后'
}

# 中文停用词 (用于句间相似度计算)
CHINESE_STOPWORDS = {
    '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个',
    '上', '也', '很', '到', '说', '去', '你', '会', '着', '没有', '他们', '我们',
    '他', '她', '它', '被', '比', '吧', '吗', '呢',
    '这', '那', '要', '没', '来', '给', '上面', '两个', '嘛',
    '应该', '对', '好', '可以', '做', '用'
}

# ==============================================================================
# 2. 初始化 NLP 引擎
# ==============================================================================

print(">>> [系统初始化] 正在加载 NLP 模型...")

# 检查 GPU 可用性
use_gpu = torch.cuda.is_available()
print(f"    GPU 状态: {'可用 (加速开启)' if use_gpu else '不可用 (使用 CPU)'}")

try:
    # 初始化 Stanza 管道 (句法分析核心)
    nlp = stanza.Pipeline(
        lang='zh',
        processors='tokenize,pos,lemma,depparse,constituency',
        use_gpu=use_gpu,
        logging_level='WARN'  # 减少日志干扰
    )

    # 注册任务词汇到 Jieba (分词核心)
    print("    正在注册特定任务词汇到 Jieba 分词器...")
    count_added = 0
    for task_words in TASK_VOCAB_MAP.values():
        for word in task_words:
            jieba.add_word(word)
            count_added += 1
    print(f"    成功注册 {count_added} 个专业词汇。")

except Exception as e:
    print(f"!!! 初始化失败: {e}")
    exit(1)


# ==============================================================================
# 3. 核心算法函数库
# ==============================================================================

def get_dependency_tree_height(sentence):
    """计算依存句法树的高度 (深度)"""
    if not sentence or not sentence.words: return 0
    # 构建邻接表
    nodes = {word.id: [] for word in sentence.words}
    root = None
    for word in sentence.words:
        if word.head == 0:
            root = word.id
        else:
            if word.head in nodes:
                nodes[word.head].append(word.id)

    if root is None: return 0

    # BFS 寻找最大深度
    queue = [(root, 1)]
    max_height = 0
    visited = set()

    while queue:
        curr_id, height = queue.pop(0)
        if curr_id in visited: continue
        visited.add(curr_id)
        max_height = max(max_height, height)

        if curr_id in nodes:
            for child_id in nodes[curr_id]:
                queue.append((child_id, height + 1))
    return max_height


def get_constituency_tree_height(tree_node):
    """迭代法计算成分句法树高度"""
    if not tree_node: return 0
    queue = [(tree_node, 1)]
    max_height = 0
    while queue:
        curr_node, curr_height = queue.pop(0)
        max_height = max(max_height, curr_height)
        if curr_node.children:
            for child in curr_node.children:
                queue.append((child, curr_height + 1))
    return max_height


def calculate_vocabulary_richness(tokens):
    """计算词汇丰富度指标 (TTR, MATTR, Brunet's W, Honore's H)"""
    N = len(tokens)
    V = len(set(tokens))
    res = {}

    if N == 0:
        return {k: 0 for k in ['ttr', 'mattr', 'brunet_w', 'honore_h']}

    # 1. TTR
    res['ttr'] = V / N

    # 2. MATTR (移动平均TTR，窗口50)
    window = 50
    if N < window:
        res['mattr'] = V / N
    else:
        # 使用列表推导式计算滑动窗口
        ttr_scores = [len(set(tokens[i: i + window])) / window for i in range(N - window + 1)]
        res['mattr'] = np.mean(ttr_scores)

    # 3. Brunet's W (V = N ^ (W ^ -0.165) -> logV = W^-0.165 * logN)
    # 简化计算: W = N^(V^-0.165) 是常见近似，或根据公式反推
    # 标准公式: W = N^(V**-0.172) 这里的参数可能因研究而异，沿用你之前的逻辑
    res['brunet_w'] = N ** (V ** -0.165) if V > 1 else 0

    # 4. Honore's H
    # Formula: H = 100 * log(N) / (1 - V1/V), where V1 is count of hapax legomena
    counts = Counter(tokens)
    V1 = sum(1 for v in counts.values() if v == 1)
    if V == V1:
        res['honore_h'] = 0
    else:
        res['honore_h'] = 100 * (math.log(N) / (1 - (V1 / V)))

    return res


def calculate_fluency(raw_text_list):
    """
    计算流畅性特征。
    逻辑: 忽略标点后，计算相邻重复(Stuttering)和填充词(Filled Pauses)。
    """
    filled_pauses = 0
    clean_words = []

    for w in raw_text_list:
        if w in CHINESE_FILLED_PAUSES:
            filled_pauses += 1
            continue  # 填充词不进入重复检测序列

        # 过滤标点和特殊符号，只保留汉字或字母数字
        if re.search(r'[\u4e00-\u9fa5a-zA-Z0-9]', w):
            clean_words.append(w)

    # 计算相邻重复
    fragments = 0
    for i in range(len(clean_words) - 1):
        if clean_words[i] == clean_words[i + 1]:
            fragments += 1

    return filled_pauses, fragments


def calculate_repetitiveness(stanza_doc, stopwords):
    """计算句间余弦相似度 (内容重复性)"""
    # 将 stanza 句子对象转换为文本列表
    sentences = [' '.join([w.text for w in s.words]) for s in stanza_doc.sentences]

    if len(sentences) < 2:
        return {'avg_cosine_distance': 0, 'highly_similar_pair_ratio': 0}

    try:
        vec = CountVectorizer(stop_words=list(stopwords))
        X = vec.fit_transform(sentences)

        # 如果词表为空(全是停用词)
        if X.shape[1] == 0:
            return {'avg_cosine_distance': 0, 'highly_similar_pair_ratio': 0}

        # 计算距离矩阵 (Distance = 1 - Similarity)
        dist_mat = cosine_distances(X)

        # 提取上三角矩阵 (不含对角线)
        upper_tri = dist_mat[np.triu_indices(len(sentences), k=1)]

        if len(upper_tri) == 0:
            return {'avg_cosine_distance': 0, 'highly_similar_pair_ratio': 0}

        avg_dist = np.mean(upper_tri)
        # 高相似度 = 距离小于阈值 (例如 0.3)
        high_sim_ratio = np.sum(upper_tri < 0.3) / len(upper_tri)

        return {'avg_cosine_distance': avg_dist, 'highly_similar_pair_ratio': high_sim_ratio}

    except Exception:
        return {'avg_cosine_distance': 0, 'highly_similar_pair_ratio': 0}


# ==============================================================================
# 4. 单样本特征提取主逻辑
# ==============================================================================

def extract_features_for_doc(text, stanza_doc, markers, info_units, task_id):
    """
    提取单个文档的所有特征。
    """
    feat = {}

    # --- A. 基础计数与预处理 ---
    # Stanza 词列表 (用于句法/词性)
    stanza_tokens = [w.text for s in stanza_doc.sentences for w in s.words]
    n_stanza_tokens = len(stanza_tokens)
    if n_stanza_tokens == 0: return None  # 跳过空文档

    # Jieba 词列表 (用于流畅性/任务相关性，更贴近口语)
    jieba_tokens = jieba.lcut(text)
    n_jieba_tokens = len(jieba_tokens) if len(jieba_tokens) > 0 else 1

    feat['total_chars'] = len(text)
    feat['total_words'] = n_stanza_tokens

    # --- B. 任务相关性 (Task Relevance) [聚合特征] ---
    # 逻辑: 检查文本中有多少词属于当前任务的核心词表
    target_vocab = TASK_VOCAB_MAP.get(task_id, set())
    relevant_count = sum(1 for w in jieba_tokens if w in target_vocab)

    if target_vocab:
        feat['task_relevant_content_ratio'] = relevant_count / n_jieba_tokens
    else:
        feat['task_relevant_content_ratio'] = 0  # 未知任务或无词表

    # --- C. 流畅性 (Fluency) ---
    fps, frags = calculate_fluency(jieba_tokens)
    feat['filled_pause_count'] = fps
    feat['filled_pause_ratio'] = fps / n_jieba_tokens
    feat['word_fragment_count'] = frags
    feat['word_fragment_ratio'] = frags / n_jieba_tokens

    # --- D. 词汇丰富度 (Lexical Richness) ---
    richness = calculate_vocabulary_richness(stanza_tokens)
    feat.update(richness)

    # --- E. 词性特征 (POS) ---
    # 获取所有词性标签
    pos_tags = [w.upos for s in stanza_doc.sentences for w in s.words]
    n_pos = len(pos_tags)
    pos_counts = Counter(pos_tags)

    # 1. 计算各类词性的 Count 和 Ratio
    target_pos_types = ['NOUN', 'VERB', 'ADJ', 'ADV', 'PRON', 'ADP', 'AUX', 'NUM', 'PART', 'CCONJ']
    for p in target_pos_types:
        c = pos_counts.get(p, 0)
        feat[f'pos_count_{p}'] = c
        feat[f'pos_ratio_{p}'] = c / n_pos if n_pos > 0 else 0

    # 2. 计算派生比率
    noun_c = pos_counts.get('NOUN', 0) + pos_counts.get('PROPN', 0)
    verb_c = pos_counts.get('VERB', 0)
    pron_c = pos_counts.get('PRON', 0)
    content_c = noun_c + verb_c + pos_counts.get('ADJ', 0) + pos_counts.get('ADV', 0)
    func_c = n_pos - content_c

    feat['noun_to_verb_ratio'] = noun_c / verb_c if verb_c > 0 else 0
    feat['pronoun_to_noun_ratio'] = pron_c / noun_c if noun_c > 0 else 0
    feat['content_to_function_ratio'] = content_c / func_c if func_c > 0 else 0
    feat['syntactic_idea_density'] = (verb_c + pos_counts.get('ADJ', 0) + pos_counts.get('ADV', 0)) / n_pos

    # --- F. 句法特征 (Syntax) ---
    num_sents = len(stanza_doc.sentences)
    if num_sents > 0:
        # 1. 依存句法
        # 计算树高
        dep_heights = [get_dependency_tree_height(s) for s in stanza_doc.sentences]
        feat['dependency_mean_height'] = np.mean(dep_heights)
        feat['dependency_max_height'] = np.max(dep_heights)

        # 计算特定依存关系 (nsubj, obj, etc.)
        all_deprels = [w.deprel for s in stanza_doc.sentences for w in s.words]
        dep_counts = Counter(all_deprels)
        for rel in ['nsubj', 'obj', 'advmod', 'amod']:
            c = dep_counts.get(rel, 0)
            feat[f'deprel_count_{rel}'] = c
            feat[f'deprel_ratio_{rel}'] = c / n_stanza_tokens

        # 平均依存距离
        dists = [abs(w.id - w.head) for s in stanza_doc.sentences for w in s.words if w.head != 0]
        feat['mean_dependency_distance'] = np.mean(dists) if dists else 0

        # 2. 成分句法
        const_heights = [get_constituency_tree_height(s.constituency) for s in stanza_doc.sentences if s.constituency]
        if const_heights:
            feat['constituency_mean_height'] = np.mean(const_heights)
            feat['constituency_max_height'] = np.max(const_heights)
            feat['constituency_std_height'] = np.std(const_heights)
            feat['constituency_median_height'] = np.median(const_heights)
        else:
            feat['constituency_mean_height'] = 0
            feat['constituency_max_height'] = 0
            feat['constituency_std_height'] = 0
            feat['constituency_median_height'] = 0
    else:
        # 无句子的情况，补0
        feat['dependency_mean_height'] = 0
        feat['mean_dependency_distance'] = 0
        feat['constituency_mean_height'] = 0

    # --- G. 语篇与语义 (Discourse & Semantics) ---
    # 话语标记
    if markers:
        for cat, words in markers.items():
            c = sum(1 for w in stanza_tokens if w in words)
            feat[f'marker_count_{cat}'] = c
            feat[f'marker_ratio_{cat}'] = c / n_stanza_tokens

    # 内容重复性
    rep_feats = calculate_repetitiveness(stanza_doc, CHINESE_STOPWORDS)
    feat.update(rep_feats)

    # 外部信息单元 (如果提供了文件)
    if info_units:
        # 简单的字符串匹配计数
        unit_hits = 0
        for unit in info_units:
            unit_hits += text.count(unit)
        feat['semantic_info_unit_count'] = unit_hits
        feat['semantic_idea_density'] = unit_hits / n_stanza_tokens if n_stanza_tokens > 0 else 0

    return feat


# ==============================================================================
# 5. 批处理主流程
# ==============================================================================

def main():
    # 1. 加载外部资源
    markers = load_discourse_markers(MARKER_DIR)
    info_units = load_info_units(INFO_UNITS_FILE)

    if markers: print(f">>> 已加载 {len(markers)} 类话语标记。")
    if info_units: print(f">>> 已加载 {len(info_units)} 条信息单元。")

    # 2. 读取所有文本文件
    print("\n>>> [阶段 1/3] 扫描并读取文本文件...")
    data_entries = []

    file_counter = 0

    for label in CLASSES:
        label_dir = os.path.join(TEXT_DIR, label)
        if not os.path.exists(label_dir):
            print(f"警告: 目录不存在 {label_dir}")
            continue

        # 遍历每个用户文件夹
        for user_id in os.listdir(label_dir):
            user_path = os.path.join(label_dir, user_id)
            if not os.path.isdir(user_path): continue

            # 排序文件以确定任务顺序 (Task 1, 2, 3)
            # 假设文件名为 xxx_1.txt 或按字母顺序排列
            txt_files = sorted([f for f in os.listdir(user_path) if f.endswith(".txt")])

            task_idx = 1
            for txt_name in txt_files:
                txt_path = os.path.join(user_path, txt_name)
                try:
                    with open(txt_path, 'r', encoding='utf-8') as f:
                        content = f.read().strip()

                    if not content: continue

                    # 确定任务ID
                    curr_task_id = f"task_{task_idx}" if task_idx <= 3 else "task_unknown"

                    data_entries.append({
                        'text': content,
                        'user_id': user_id,
                        'label': label,
                        'filename': txt_name,
                        'task_id': curr_task_id
                    })

                    task_idx += 1
                    file_counter += 1

                except Exception as e:
                    print(f"读取错误 {txt_path}: {e}")

    print(f"    共读取到 {len(data_entries)} 个有效文本样本。")

    # 3. 批量 NLP 处理 (Stanza)
    print("\n>>> [阶段 2/3] 执行 Stanza NLP 分析 (这可能需要几分钟)...")
    texts = [d['text'] for d in data_entries]
    stanza_docs = []

    # --- 修复部分开始 ---
    total_docs = len(texts)
    try:
        for i, text in enumerate(texts):
            # 逐条处理
            doc = nlp(text)
            stanza_docs.append(doc)

            # 每处理 100 条打印一次进度
            if (i + 1) % 100 == 0:
                print(f"    进度: {i + 1}/{total_docs} 已完成...")

    except Exception as e:
        print(f"Stanza 处理出错 (索引 {i}): {e}")
        return

    # 4. 特征提取与聚合
    print("\n>>> [阶段 3/3] 提取特征并生成 CSV...")
    final_results = []

    for i, doc in enumerate(stanza_docs):
        meta = data_entries[i]

        try:
            # 提取特征
            feats = extract_features_for_doc(
                text=meta['text'],
                stanza_doc=doc,
                markers=markers,
                info_units=info_units,
                task_id=meta['task_id']
            )

            if feats:
                # 合并元数据
                feats['user_id'] = meta['user_id']
                feats['label'] = meta['label']
                feats['task'] = meta['filename']  # 原始文件名
                feats['task_id_internal'] = meta['task_id']  # 内部使用的ID (可选保存)

                final_results.append(feats)

        except Exception as e:
            print(f"特征提取失败 (用户: {meta['user_id']}, 文件: {meta['filename']}): {e}")
            import traceback
            traceback.print_exc()

    # 5. 保存结果
    if not final_results:
        print("错误: 未生成任何结果数据。")
        return

    df = pd.DataFrame(final_results).fillna(0)

    # 调整列顺序: ID信息在前，特征在后
    meta_cols = ['user_id', 'label', 'task', 'task_id_internal']
    feat_cols = sorted([c for c in df.columns if c not in meta_cols])
    df = df[meta_cols + feat_cols]

    try:
        df.to_csv(OUTPUT_CSV_PATH, index=False, encoding='utf-8-sig')
        print(f"\n>>> [完成] 特征提取结束！")
        print(f"    结果已保存至: {OUTPUT_CSV_PATH}")
        print(f"    包含样本数: {len(df)}")
        print(f"    特征总维度: {len(feat_cols)}")
        print(f"    前 5 行预览:")
        print(df.head())
    except PermissionError:
        print(f"\n!!! 保存失败: 请关闭正在打开的 CSV 文件: {OUTPUT_CSV_PATH}")


# 辅助函数: 加载文件 (简化版)
def load_discourse_markers(path):
    if not os.path.exists(path): return {}
    m = {}
    for f in os.listdir(path):
        if f.endswith('.txt'):
            k = os.path.splitext(f)[0]
            with open(os.path.join(path, f), 'r', encoding='utf-8') as file:
                m[k] = {line.strip() for line in file if line.strip()}
    return m


def load_info_units(path):
    if not path.exists(): return []
    with open(path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]


if __name__ == "__main__":
    main()