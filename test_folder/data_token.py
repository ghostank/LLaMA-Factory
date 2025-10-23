from transformers import AutoTokenizer
import json
from tqdm import tqdm
import numpy as np

# 模型和数据路径
model_name = "/home/uav/.cache/modelscope/hub/Qwen/Qwen3-4B-Thinking-2507"
data_path = "/data0/code/lf_fork/LLaMA-Factory/data/uav/test_N_M_3856_relative_simple.jsonl"

# 加载 tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

# 读取 JSONL 数据（每行一个样本）
data = []
with open(data_path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            data.append(json.loads(line))

print(f"📄 样本总数: {len(data)}")

# 统计 tokens
lengths = []
for item in tqdm(data, desc="Tokenizing"):
    messages = item.get("messages", [])
    # 拼接成 ChatML 格式文本
    text = ""
    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "")
        text += f"<|{role}|>\n{content}\n"

    tokenized = tokenizer(text, truncation=False, add_special_tokens=True)
    lengths.append(len(tokenized["input_ids"]))

# 转 numpy 数组统计
lengths = np.array(lengths)
print("\n📊 Token统计结果：")
print(f"平均长度: {lengths.mean():.1f}")
print(f"中位数: {np.median(lengths):.1f}")
print(f"最大长度: {lengths.max()}")
print(f"90分位: {np.percentile(lengths, 90):.0f}")
print(f"95分位: {np.percentile(lengths, 95):.0f}")
print(f"99分位: {np.percentile(lengths, 99):.0f}")
