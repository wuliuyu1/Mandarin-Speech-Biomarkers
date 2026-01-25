import pandas as pd
import os

# ================= 配置区域 =================
# 1. 文件路径配置
PATH_CONFIG = {
    # 主文件路径 (语义特征)
    "main": r"D:\Code\Project\SCI_1\features_semantics_first.csv",

    # 待合并的文件路径
    "clip": r"D:\Code\Project\SCI_1\clip_scores_second.csv",
    "silence": r"D:\Code\Project\SCI_1\Feature extraction\Silence duration\silence_analysis_results.csv",
    "special": r"D:\Code\Project\SCI_1\第三次实验结果\clip_text_gender_silence_Seventh_final.csv",

    # 【修改点】输出文件路径
    "output": r"D:\Code\Project\SCI_1\clip_silence_gender_third.csv"
}

# 2. 关键列名映射配置
# 格式： "标识符列名": "需要提取的数据列名列表"
MERGE_CONFIG = {
    # CLIP 文件配置
    "clip": {
        "id_col": "task",
        "data_cols": ["AltCLIP Score", "CLIP score"]
    },
    # 静默分析文件配置
    "silence": {
        "id_col": "task",
        "data_cols": ["silence_duration_s", "silence_percentage"]
    },
    # 特殊文件配置 (需要插到前面的列)
    "special": {
        "id_col": "task",
        "data_cols": ["gender", "age", "education years", "MMSE", "MoCA"]
    }
}


# ===========================================

def clean_id(series):
    """辅助函数：清理ID列 (移除空格，移除.txt后缀，确保格式统一)"""
    return series.astype(str).str.replace('.txt', '', regex=False).str.strip()


def robust_merge(main_df, file_path, config_key, main_id_col):
    """
    健壮的合并函数：包含文件检查、列名检查、自动清洗和匹配统计
    """
    # 1. 检查文件是否存在
    if not os.path.exists(file_path):
        print(f"[警告] 文件不存在，跳过: {file_path}")
        return main_df

    print(f"\n--- 正在处理: {os.path.basename(file_path)} ---")

    try:
        # 2. 预读取表头，检查列名是否匹配
        header_df = pd.read_csv(file_path, nrows=0)
        available_cols = header_df.columns.tolist()

        target_id_col = MERGE_CONFIG[config_key]["id_col"]
        target_data_cols = MERGE_CONFIG[config_key]["data_cols"]

        # 检查标识符列是否存在
        if target_id_col not in available_cols:
            print(f"[错误] 在文件中找不到标识符列 '{target_id_col}'")
            print(f"       -> 文件实际包含的列: {available_cols}")
            return main_df

        # 检查数据列是否存在 (自动过滤不存在的列)
        valid_data_cols = [c for c in target_data_cols if c in available_cols]
        if not valid_data_cols:
            print(f"[错误] 在文件中找不到任何配置中指定的数据列: {target_data_cols}")
            return main_df

        # 3. 读取数据
        cols_to_read = [target_id_col] + valid_data_cols
        sub_df = pd.read_csv(file_path, usecols=cols_to_read)

        # 4. 数据清洗 (关键步骤：清洗ID以确保能匹配上)
        main_ids_clean = clean_id(main_df[main_id_col])
        sub_ids_clean = clean_id(sub_df[target_id_col])
        sub_df[target_id_col] = sub_ids_clean

        # 5. 计算匹配率 (用于验证)
        matched_ids = set(main_ids_clean) & set(sub_ids_clean)
        match_rate = len(matched_ids) / len(main_df) * 100
        print(f"[信息] 匹配统计: 成功匹配 {len(matched_ids)} / {len(main_df)} 行 ({match_rate:.1f}%)")

        if len(matched_ids) == 0:
            print("[严重警告] 匹配数量为 0！请检查两张表的 ID 格式是否差异过大。")
            return main_df

        # 6. 执行合并
        # 如果子表的ID列名和主表不一样，先改名，方便 merge
        if target_id_col != main_id_col:
            sub_df = sub_df.rename(columns={target_id_col: main_id_col})

        # 左合并 (Left Join) 保证主表数据不丢失
        merged_df = pd.merge(main_df, sub_df, on=main_id_col, how='left')
        return merged_df

    except Exception as e:
        print(f"[错误] 处理文件时发生异常: {e}")
        return main_df


# ================= 主程序流程 =================

print("1. 正在加载主文件...")
if not os.path.exists(PATH_CONFIG["main"]):
    print(f"[错误] 主文件未找到: {PATH_CONFIG['main']}")
    exit()

df_main = pd.read_csv(PATH_CONFIG["main"])

# 自动确定主文件的标识符列 (通常是第3列，即索引2)
main_id_col = df_main.columns[2]
print(f"[信息] 主文件标识符列为: '{main_id_col}'")

# 对主文件的ID进行清洗
df_main[main_id_col] = clean_id(df_main[main_id_col])

# 2. 依次合并各个文件
df_main = robust_merge(df_main, PATH_CONFIG["clip"], "clip", main_id_col)
df_main = robust_merge(df_main, PATH_CONFIG["silence"], "silence", main_id_col)
df_main = robust_merge(df_main, PATH_CONFIG["special"], "special", main_id_col)

# =======================================================
# 3. 调整列顺序 (核心需求：前3列 -> 特殊5列 -> 其他列)
# =======================================================
print("\n正在调整最终列顺序...")

# A. 获取前三列 (通常是 user_id, label, task)
fixed_cols = df_main.columns[:3].tolist()

# B. 获取我们要插入的特殊列 (gender, age, education, MMSE, MoCA)
# 使用列表推导式，确保只包含那些真正存在于 DataFrame 中的列
special_cols_target = MERGE_CONFIG["special"]["data_cols"]
special_cols_exist = [c for c in special_cols_target if c in df_main.columns]

# C. 获取所有剩余的列
other_cols = [c for c in df_main.columns if c not in fixed_cols and c not in special_cols_exist]

# D. 拼接最终顺序
final_order = fixed_cols + special_cols_exist + other_cols

# E. 应用新顺序
df_main = df_main[final_order]
print(
    f"[信息] 列顺序调整完毕: 固定列({len(fixed_cols)}) + 特殊列({len(special_cols_exist)}) + 其他列({len(other_cols)})")

# =======================================================

# 4. 保存结果
print(f"\n正在保存文件到: {PATH_CONFIG['output']}")
try:
    df_main.to_csv(PATH_CONFIG['output'], index=False, encoding='utf-8-sig')
    print("[成功] 处理完成！")

    print("\n--- 最终结果预览 (前10列) ---")
    print(df_main.iloc[:, :10].head())

except Exception as e:
    print(f"[错误] 保存文件失败: {e}")