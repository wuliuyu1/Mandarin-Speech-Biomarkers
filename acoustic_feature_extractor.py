# -*- coding: utf-8 -*-
"""
本脚本用于从音频文件中提取全面的声学特征（底层特征 + MFCC统计量），
并将其与已有的语言学特征CSV文件进行合并，
最终生成一个包含两种特征的综合特征文件。

新增特征：
- 基频 (F0) 相关统计量
- Jitter 和 Shimmer
- 谐波噪声比 (HNR)
- 强度 (Intensity)
- 共振峰 (Formants)
- 语速和停顿相关特征

流程：
1.  遍历指定目录下的所有.wav音频文件，提取全面的声学特征。
2.  加载一个包含语言学特征的CSV文件。
3.  基于 user_id, label, 和 task 将声学与语言学特征进行合并。
4.  将合并后的完整特征表保存为新的CSV文件。
"""
import pandas as pd
import numpy as np
import librosa
import parselmouth  # 引入Praat的Python接口
from parselmouth.praat import call as praat_call  # praat的调用函数
from scipy.stats import skew, kurtosis
from pathlib import Path
from typing import Dict, Optional, List
from tqdm import tqdm  # [新增] 引入进度条库

# --- 1. 配置区域 ---

# --- 基础路径配置 ---
# 请根据您的实际路径修改项目的根目录
BASE_DIR = Path(r"D:\Code\Project\SCI_1")

# --- 输入路径 ---
# 音频文件的根目录, 结构应为: .../WAVs/AD/user_01/task_a.wav
AUDIO_DIR = BASE_DIR / "WAVs"
# 语言学特征CSV的输入路径
LINGUISTIC_CSV_PATH = BASE_DIR / "clip_silence_gender_third.csv"

# --- 输出路径 ---
# 最终合并后文件的输出路径
MERGED_OUTPUT_CSV_PATH = BASE_DIR / "clip_text_acoustic_forth.csv"

# --- 参数配置 ---
# 类别定义
CLASSES: List[str] = ["AD", "MCI", "HC"]
# MFCC维度 (根据论文或实验需求设定)
N_MFCC: int = 42
# librosa进行FFT所需的最小样本数，过短的音频将被跳过
MIN_SAMPLES_FOR_FFT: int = 2048


# --- 2. 辅助函数：声学特征提取  ---

def extract_comprehensive_acoustic_features(audio_path: Path, n_mfcc: int) -> Optional[Dict[str, float]]:
    """
    从单个音频文件中加载音频，提取全面的声学特征。
    """
    features = {}
    try:
        # =====================================================================
        # Part 1: 使用 Parselmouth 提取底层声学特征
        # =====================================================================
        snd = parselmouth.Sound(str(audio_path))

        # --- F0 / Pitch Features ---
        pitch = praat_call(snd, "To Pitch", 0.0, 75, 500)
        pitch_values = pitch.selected_array['frequency']
        voiced_pitch_values = pitch_values[pitch_values > 0]

        # --- Jitter & Shimmer ---
        if len(voiced_pitch_values) > 0:
            features['f0_mean'] = np.mean(voiced_pitch_values)
            features['f0_std'] = np.std(voiced_pitch_values)
            features['f0_max'] = np.max(voiced_pitch_values)
            features['f0_min'] = np.min(voiced_pitch_values)

            point_process = praat_call(pitch, "To PointProcess")
            features['jitter_local'] = praat_call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
            features['shimmer_local'] = praat_call((snd, point_process), "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3,
                                                   1.6)

        else:
            features['f0_mean'] = 0;
            features['f0_std'] = 0;
            features['f0_max'] = 0;
            features['f0_min'] = 0
            features['jitter_local'] = 0;
            features['shimmer_local'] = 0

        # --- HNR, Intensity, Formants ---
        harmonicity = praat_call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
        hnr_mean = praat_call(harmonicity, "Get mean", 0, 0)
        features['hnr_mean'] = hnr_mean if isinstance(hnr_mean, float) else 0

        intensity = praat_call(snd, "To Intensity", 100, 0.0)
        intensity_mean = praat_call(intensity, "Get mean", 0, 0, "energy")
        features['intensity_mean'] = intensity_mean if isinstance(intensity_mean, float) else 0

        formant = praat_call(snd, "To Formant (burg)", 0.0, 5.0, 5500, 0.025, 50)
        for i in range(1, 5):
            formant_mean = praat_call(formant, "Get mean", i, 0, 0, "hertz")
            features[f'f{i}_mean'] = formant_mean if isinstance(formant_mean, float) else 0

        # --- Pauses ---
        textgrid = praat_call(snd, "To TextGrid (silences)", 100, 0, -25, 0.3, 0.1, "silent", "sounding")

        # [修改] 下面的total_duration和speaking_duration现在是用于计算的中间变量
        total_duration = praat_call(snd, "Get total duration")

        speaking_duration = 0
        sounding_intervals = 0
        try:
            sounding_intervals = praat_call(textgrid, "Get number of intervals", 2)
            for i in range(1, sounding_intervals + 1):
                speaking_duration += praat_call(textgrid, "Get duration of interval", 2, i)
        except parselmouth.PraatError:
            pass

        n_pauses = praat_call(textgrid, "Get number of intervals", 1)
        pause_duration = total_duration - speaking_duration

        # [修改] 只添加需要的特征到字典中
        features['pause_duration'] = pause_duration
        features['n_pauses'] = n_pauses
        features['pause_rate'] = n_pauses / total_duration if total_duration > 0 else 0
        features['avg_pause_duration'] = pause_duration / n_pauses if n_pauses > 0 else 0

        # =====================================================================
        # Part 2: 使用 Librosa 提取 MFCC 统计特征
        # =====================================================================
        y, sr = librosa.load(audio_path, sr=None)
        if len(y) < MIN_SAMPLES_FOR_FFT:
            # [修改] 使用 tqdm.write 代替 print，避免打断进度条
            tqdm.write(f"  [警告] 音频文件太短，跳过MFCC提取: {audio_path.name}")
        else:
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)

            mfcc_mean_t = np.mean(mfccs, axis=1);
            mfcc_var_t = np.var(mfccs, axis=1)
            mfcc_skew_t = skew(mfccs, axis=1);
            mfcc_kurt_t = kurtosis(mfccs, axis=1)

            for i in range(n_mfcc):
                features[f'mfcc_mean_t_{i}'] = mfcc_mean_t[i]
                features[f'mfcc_var_t_{i}'] = mfcc_var_t[i]
                features[f'mfcc_skew_t_{i}'] = mfcc_skew_t[i]
                features[f'mfcc_kurt_t_{i}'] = mfcc_kurt_t[i]

            features['mfcc_mean_vec_skew'] = skew(mfcc_mean_t)
            features['mfcc_mean_vec_kurtosis'] = kurtosis(mfcc_mean_t)

        return features

    except Exception as e:
        # [修改] 使用 tqdm.write 输出错误信息
        tqdm.write(f"  [错误] 处理音频文件 {audio_path.name} 时出错: {e}")
        return None


# --- 3. 主处理流程 ---

def main():
    """
    主函数，执行声学特征提取、加载语言学特征、合并并保存的完整流程。
    """
    if not AUDIO_DIR.exists():
        print(f"致命错误：音频根目录不存在: {AUDIO_DIR}")
        return

    # =========================================================================
    # --- 阶段1: 声学特征提取 ---
    # =========================================================================
    print("--- 阶段1: 开始提取全面的声学特征 ---")

    # [修改] 步骤 1.1: 预扫描文件
    # 先收集所有待处理的文件路径，以便 tqdm 知道总数
    print("正在扫描音频目录结构...")
    file_tasks = []  # 存储待处理任务的元数据

    for label in CLASSES:
        class_path = AUDIO_DIR / label
        if not class_path.is_dir():
            print(f"警告：找不到类别目录 {class_path}，跳过。")
            continue

        for user_path in class_path.iterdir():
            if not user_path.is_dir(): continue

            user_id = user_path.name
            for audio_file_path in user_path.glob("*.wav"):
                task_name = audio_file_path.stem
                # 将任务信息打包
                file_tasks.append({
                    'path': audio_file_path,
                    'user_id': user_id,
                    'label': label,
                    'task': task_name
                })

    total_files = len(file_tasks)
    print(f"扫描完成，共发现 {total_files} 个音频文件。")

    if total_files == 0:
        print("错误：未找到任何wav文件，程序终止。")
        return

    # [修改] 步骤 1.2: 使用 tqdm 进行带进度条的处理
    all_acoustic_data = []
    processed_count = 0

    # tqdm 包装迭代器，desc为进度条前缀，unit为单位
    for task_info in tqdm(file_tasks, total=total_files, desc="提取声学特征", unit="audio"):

        audio_file_path = task_info['path']

        # --- 调用特征提取函数 ---
        acoustic_features = extract_comprehensive_acoustic_features(audio_file_path, n_mfcc=N_MFCC)

        if acoustic_features:
            acoustic_features['user_id'] = task_info['user_id']
            acoustic_features['label'] = task_info['label']
            acoustic_features['task'] = task_info['task']
            all_acoustic_data.append(acoustic_features)
            processed_count += 1

    if not all_acoustic_data:
        print("\n错误：未能从任何音频文件中成功提取声学特征。任务中止。")
        return

    # 将所有提取的特征转换为DataFrame，并用0填充缺失值
    df_acou = pd.DataFrame(all_acoustic_data).fillna(0)
    print(f"\n声学特征提取完成。")
    print(f"  成功提取: {processed_count}/{total_files} 个样本 (失败/跳过: {total_files - processed_count})。")

    # =========================================================================
    # --- 阶段2: 加载已有的语言学特征 (无变化) ---
    # =========================================================================
    print("\n--- 阶段2: 开始加载语言学特征 ---")
    try:
        if not LINGUISTIC_CSV_PATH.exists():
            raise FileNotFoundError
        df_ling = pd.read_csv(LINGUISTIC_CSV_PATH)
        if df_ling.empty:
            print(f"警告：语言学特征文件 {LINGUISTIC_CSV_PATH} 为空。")
            return
        print(f"成功加载语言学特征文件，共 {len(df_ling)} 条样本。")
    except FileNotFoundError:
        print(f"错误：找不到语言学特征文件: {LINGUISTIC_CSV_PATH}")
        return
    except Exception as e:
        print(f"读取语言学特征文件时发生未知错误: {e}")
        return

    # =========================================================================
    # --- 阶段3: 合并语言学与声学特征 (无变化) ---
    # =========================================================================
    print("\n--- 阶段3: 开始合并特征 ---")
    merge_keys = ['user_id', 'label', 'task']

    # 健壮性检查：确保两个DataFrame都有合并键
    missing_ling = [k for k in merge_keys if k not in df_ling.columns]
    missing_acou = [k for k in merge_keys if k not in df_acou.columns]

    if missing_ling or missing_acou:
        print(f"错误：DataFrame缺少合并所需的键。")
        if missing_ling: print(f"  语言学文件缺少: {missing_ling}")
        if missing_acou: print(f"  声学特征缺少: {missing_acou}")
        return

    df_merged = pd.merge(df_ling, df_acou, on=merge_keys, how='inner')

    if df_merged.empty:
        print("\n警告：合并后没有任何匹配的样本。请检查CSV中的ID与文件夹名是否一致。")
        return

    print(f"特征合并完成，共得到 {len(df_merged)} 条匹配的完整样本。")

    # =========================================================================
    # --- 阶段4: 整理列顺序并保存最终结果 (无变化) ---
    # =========================================================================
    print("\n--- 阶段4: 保存最终的全特征文件 ---")
    id_cols = ['user_id', 'label', 'task']
    ling_cols = [col for col in df_ling.columns if col not in id_cols]
    acou_cols = [col for col in df_acou.columns if col not in id_cols]
    final_ordered_cols = id_cols + ling_cols + sorted(acou_cols)

    df_final = df_merged[final_ordered_cols]

    try:
        # 确保输出目录存在
        MERGED_OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

        df_final.to_csv(MERGED_OUTPUT_CSV_PATH, index=False, encoding='utf-8-sig')
        print(f"\n任务全部完成！")
        print(f"最终的全特征文件已保存到: {MERGED_OUTPUT_CSV_PATH}")
        print("\n最终DataFrame的前5行预览:")
        print(df_final.head())
    except Exception as e:
        print(f"保存文件时出错: {e}")


if __name__ == "__main__":
    main()