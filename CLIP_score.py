import os
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
import gc  # 用于垃圾回收，释放内存

# --- 导入模型库 ---
# 1. AltCLIP
from transformers import AltCLIPModel, AltCLIPProcessor
# 2. Chinese-CLIP
import cn_clip.clip as cn_clip_lib
from cn_clip.clip import load_from_name as load_cn_clip

# --- 配置部分 ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 路径设置
IMAGE_DIR = r"D:\Code\Project\SCI_1\Image"
TEXT_ROOT_DIR = r"D:\Code\Project\SCI_1\Text\zzy"
OUTPUT_CSV_PATH = r"D:\Code\Project\SCI_1\clip_scores_second.csv"  # 新的输出文件名

# 模型设置
ALTCLIP_PATH = r"D:\Code\Project\Text_Image_AltCLIP\checkpoints\AltCLIP-XLMR-L"
CNCLIP_MODEL_NAME = "ViT-H-14"  # 注意：如果不兼容，改回 'ViT-B-16'

print(f"正在使用设备: {DEVICE}")

# ==========================================
# 第一步：构建任务列表 (不加载模型，只扫描文件)
# ==========================================
print("\n--- 阶段 1: 扫描文件并构建任务列表 ---")

all_tasks = []  # 用于存储所有的任务信息

try:
    # 1. 获取图片
    image_files = sorted([f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    image_paths = [os.path.join(IMAGE_DIR, f) for f in image_files]
    if not image_paths:
        raise FileNotFoundError("未找到图片")

    # 2. 遍历文本目录
    model_folders = sorted([d for d in os.listdir(TEXT_ROOT_DIR) if os.path.isdir(os.path.join(TEXT_ROOT_DIR, d))])

    for model_folder in model_folders:
        model_path = os.path.join(TEXT_ROOT_DIR, model_folder)

        for test_case_folder in sorted(os.listdir(model_path)):
            test_case_path = os.path.join(model_path, test_case_folder)
            if not os.path.isdir(test_case_path): continue

            # 获取文本文件
            text_files = sorted([f for f in os.listdir(test_case_path) if f.endswith(".txt")])

            if len(text_files) != len(image_paths):
                print(f"警告: 跳过 {test_case_folder}，文件数量不匹配 ({len(text_files)} vs {len(image_paths)})")
                continue

            text_paths = [os.path.join(test_case_path, f) for f in text_files]

            # 将每一对任务存入列表
            for i in range(len(image_paths)):
                all_tasks.append({
                    "user_id": test_case_folder,
                    "label": model_folder,
                    "task": os.path.basename(text_paths[i]),
                    "image_path": image_paths[i],
                    "text_path": text_paths[i],
                    "altclip_score": None,  # 占位符
                    "cnclip_score": None  # 占位符
                })

    print(f"任务扫描完成，共找到 {len(all_tasks)} 个图文对。")

except Exception as e:
    print(f"扫描文件时出错: {e}")
    exit()

if not all_tasks:
    print("没有任务需要处理，退出。")
    exit()

# ==========================================
# 第二步：计算 AltCLIP 分数
# ==========================================
print("\n--- 阶段 2: 计算 AltCLIP 分数 ---")

try:
    print(f"加载 AltCLIP 模型: {ALTCLIP_PATH} ...")
    processor = AltCLIPProcessor.from_pretrained(ALTCLIP_PATH)
    model = AltCLIPModel.from_pretrained(ALTCLIP_PATH).to(DEVICE)
    model.eval()

    print("开始 AltCLIP 推理...")
    for i, task in enumerate(tqdm(all_tasks, desc="AltCLIP")):
        try:
            with open(task['text_path'], "r", encoding="utf-8") as f:
                text_content = f.read().strip()

            if not text_content: continue

            image = Image.open(task['image_path'])

            # *** 关键修复：添加截断 ***
            inputs = processor(
                text=[text_content],
                images=image,
                return_tensors="pt",
                padding=True,
                truncation=True,  # 开启截断
                max_length=512  # 限制长度
            ).to(DEVICE)

            with torch.no_grad():
                image_features = model.get_image_features(pixel_values=inputs['pixel_values'])
                text_features = model.get_text_features(input_ids=inputs['input_ids'],
                                                        attention_mask=inputs['attention_mask'])

                # 归一化
                image_features /= image_features.norm(dim=-1, keepdim=True)
                text_features /= text_features.norm(dim=-1, keepdim=True)

                similarity = torch.matmul(image_features, text_features.T).item()

                # 保存分数
                all_tasks[i]['altclip_score'] = similarity

        except Exception as e:
            print(f"AltCLIP 错误 ({task['task']}): {e}")

    # --- 释放 AltCLIP 显存 ---
    print("释放 AltCLIP 模型以节省显存...")
    del model
    del processor
    gc.collect()
    torch.cuda.empty_cache()

except Exception as e:
    print(f"AltCLIP 阶段发生致命错误: {e}")

# ==========================================
# 第三步：计算 Chinese-CLIP 分数
# ==========================================
print("\n--- 阶段 3: 计算 Chinese-CLIP 分数 ---")

try:
    print(f"加载 Chinese-CLIP 模型: {CNCLIP_MODEL_NAME} ...")
    # 加载模型
    model, preprocess = load_cn_clip(CNCLIP_MODEL_NAME, device=DEVICE, download_root='./models')
    model.eval()

    print("开始 Chinese-CLIP 推理...")
    for i, task in enumerate(tqdm(all_tasks, desc="CN-CLIP")):
        try:
            with open(task['text_path'], "r", encoding="utf-8") as f:
                text_content = f.read().strip()

            if not text_content: continue

            # *** 关键修复：手动截断文本 ***
            # cn_clip 限制 ~52 token，强制只取前 50 个字符防止报错
            max_char = 50
            if len(text_content) > max_char:
                text_content = text_content[:max_char]

            image = Image.open(task['image_path'])

            # 预处理
            image_input = preprocess(image).unsqueeze(0).to(DEVICE)
            text_input = cn_clip_lib.tokenize([text_content]).to(DEVICE)

            with torch.no_grad():
                image_features = model.encode_image(image_input)
                text_features = model.encode_text(text_input)

                # 归一化
                image_features /= image_features.norm(dim=-1, keepdim=True)
                text_features /= text_features.norm(dim=-1, keepdim=True)

                similarity = torch.matmul(image_features, text_features.T).item()

                # 保存分数
                all_tasks[i]['cnclip_score'] = similarity

        except Exception as e:
            print(f"CN-CLIP 错误 ({task['task']}): {e}")

    # 释放显存
    del model
    del preprocess
    gc.collect()
    torch.cuda.empty_cache()

except Exception as e:
    print(f"CN-CLIP 阶段发生致命错误: {e}")

# ==========================================
# 第四步：保存最终结果
# ==========================================
print("\n--- 阶段 4: 保存结果 ---")

df = pd.DataFrame(all_tasks)

# 选择并重命名列
final_columns = ["user_id", "label", "task", "altclip_score", "cnclip_score"]
df = df[final_columns]


df.columns = ["user_id", "label", "task", "AltCLIP Score", "CLIP score"]

try:
    df.to_csv(OUTPUT_CSV_PATH, index=False, encoding='utf-8-sig')
    print(f"成功！所有计算完成。结果已保存至: {OUTPUT_CSV_PATH}")
    print(df.head())
except Exception as e:
    print(f"保存 CSV 失败: {e}")