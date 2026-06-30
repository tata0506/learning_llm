## 调用 Lesson 2 中已经定义的部分函数
## 补充连续批处理所需的辅助函数

import copy
import os
import matplotlib.pyplot as plt
import numpy as np
import random
import time
import torch
import torch.nn.functional as F  # 导入 PyTorch 的函数式接口，常用于张量操作和神经网络层的函数调用
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# 优先使用本地模型目录；若不存在则回退到 Hugging Face 的模型 ID。
local_model_dir = os.path.join(os.path.dirname(__file__), "..", "models", "gpt2")
model_name = local_model_dir if os.path.isdir(local_model_dir) else "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)


# 将 PAD token 设为 EOS token（GPT-2 常见设置）
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = model.config.eos_token_id

# 使用左侧填充，便于在右侧持续追加新 token
tokenizer.padding_side = "left"
tokenizer.truncation_side = "left"


# 构造不同长度的提示词，供模型批量处理
prompts = [
    "The quick brown fox jumped over the",
    "The rain in Spain falls",
    "What comes up must",
]

# 设置 padding=True，确保分词后张量会自动插入填充 token
inputs = tokenizer(prompts, padding=True, return_tensors="pt")



def get_next_inputs(batch, next_token_ids, past_key_values, next_tokens):
    # 构造下一轮解码输入，并同步更新文本响应与剩余 token 计数
    return {
        # -1 表示该维度由 PyTorch 自动推断剩余大小，1 表示每次仅生成一个 token
        "input_ids": next_token_ids.reshape((-1, 1)),
        # 仅保留最后一个位置并将其位置编号加一
        "position_ids": batch["position_ids"][:, -1].unsqueeze(-1) + 1,  
        # 追加形状为 [batch_size, 1] 的全 1 掩码列
        "attention_mask": torch.cat([
            batch["attention_mask"],
            torch.ones((next_token_ids.shape[0], 1)),  
        ], dim=1),
        "past_key_values": past_key_values,
        "responses": [
            r1 + r2 for r1, r2 
            in zip(batch["responses"], next_tokens)],  # 将新生成的 token 追加到响应文本中
        "tokens_remaining": [
            v - 1 for v in batch["tokens_remaining"]],  # 每生成一个 token，剩余 token 数减一
    }


def init_batch(requests):
    # 根据请求列表初始化批次输入、位置编号与元信息
    prompts = [r[0] for r in requests]
    inputs = tokenizer(prompts, padding=True, return_tensors="pt")
    
    attention_mask = inputs["attention_mask"]
    position_ids = attention_mask.long().cumsum(-1) - 1  # 计算位置编号，初始位置为 0
    position_ids.masked_fill_(attention_mask == 0, 1)  # 将填充位置的编号设为 1，确保它们在生成过程中被正确处理
    
    return {
        "position_ids": position_ids,
        "responses": copy.copy(prompts),  
        "tokens_remaining": [r[1] for r in requests],  # 初始化每个请求的剩余 token 数
        **inputs
    }


def generate_next_token(batch):
    # 对当前批次生成一步，并返回更新后的批次结构
    inputs = copy.copy(batch)
    inputs.pop("responses")   # 生成过程中不需要文本响应，后续会在 get_next_inputs 中更新；pop 操作会返回被移除的值，但这里我们不需要它，因此直接丢弃
    inputs.pop("tokens_remaining")
    
    next_token_ids, past_key_values = \
        generate_batch_tokens_with_past(inputs)
    next_tokens = tokenizer.batch_decode(next_token_ids)
    return get_next_inputs(
        batch, next_token_ids, past_key_values, next_tokens)


def merge_batches(batch1, batch2):
    # 先获取两个批次中的最大序列长度
    # 该长度可由 attention_mask 的第二维得到
    attn_mask1 = batch1["attention_mask"]
    attn_mask2 = batch2["attention_mask"]
    max_seq_len = max(attn_mask1.shape[1], attn_mask2.shape[1])
    
    # 将两个 mask 都在左侧填充到相同最大长度
    # attention mask 使用 0 作为填充值
    padding1 = max_seq_len - attn_mask1.shape[1]
    padding2 = max_seq_len - attn_mask2.shape[1]
    attn_mask1 = F.pad(attn_mask1, (padding1, 0), "constant", 0)  # 在第二维（序列维）左侧填充 padding1 个 0; (padding1, 0) 表示在左侧填充 padding1 个元素，在右侧不填充；"constant" 表示使用常数值进行填充，0 是填充值
    attn_mask2 = F.pad(attn_mask2, (padding2, 0), "constant", 0)  # F.pad 的参数说明：第一个参数是要填充的张量，第二个参数是一个元组，表示在每个维度上需要填充的元素数量；第三个参数是填充模式，这里使用 "constant" 表示使用常数值进行填充；第四个参数是填充值，这里使用 0 作为填充值。
    
    # 由于合并发生在解码后，input_ids 和 position_ids 的序列维固定为 1，
    # 因此无需填充；但 past_key_values 需要按序列维做同样的左填充。
    # past_key_values 的典型形状为：
    # [batch_size, num_heads, sequence_length, head_dim]
    past_kv1 = batch1["past_key_values"]
    past_kv2 = batch2["past_key_values"]
    
    padded_kv1 = []
    for i in range(len(past_kv1)):
        k, v = past_kv1[i] # k 和 v 的形状为 [batch_size, num_heads, sequence_length, head_dim]
        k = F.pad(k, (0, 0, padding1, 0), "constant", 0)
        v = F.pad(v, (0, 0, padding1, 0), "constant", 0)     
        padded_kv1.append((k, v))
    
    padded_kv2 = []
    for i in range(len(past_kv2)):
        k, v = past_kv2[i]
        k = F.pad(k, (0, 0, padding2, 0), "constant", 0)
        v = F.pad(v, (0, 0, padding2, 0), "constant", 0)     
        padded_kv2.append((k, v))
        
    # 所有张量形状对齐后，执行逐项合并
    input_ids = torch.concat(
        [batch1["input_ids"], batch2["input_ids"]], dim=0)
    position_ids = torch.concat(
        [batch1["position_ids"], batch2["position_ids"]], dim=0) 
    attn_mask = torch.concat([attn_mask1, attn_mask2], dim=0)
    
    past_kv = []  # 存储合并后的 past_key_values 列表，每个元素是一个 (k, v) 元组，k 和 v 都是经过填充对齐后的张量
    for i in range(len(padded_kv1)):
        k1, v1 = padded_kv1[i]
        k2, v2 = padded_kv2[i]
        k = torch.concat([k1, k2], dim=0)
        v = torch.concat([v1, v2], dim=0)
        past_kv.append((k, v))
    
    return {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "attention_mask": attn_mask,
        "past_key_values": past_kv,
        "responses": batch1["responses"] + batch2["responses"],
        "tokens_remaining": batch1["tokens_remaining"] + batch2["tokens_remaining"],
    }


def filter_batch(batch):
    # 标记剩余 token 数小于等于 0 的样本，后续将其移除
    remove_indices = []
    for i, tokens_remaining in enumerate(batch["tokens_remaining"]):
        if tokens_remaining <= 0:
            remove_indices.append(i)
    
    # 构造布尔掩码：保留未完成样本，移除已完成样本
    batch_size = batch["input_ids"].size(0)  # 获取当前批次的样本数量
    mask = torch.ones(batch_size, dtype=torch.bool)  # 初始化全为 True 的掩码，表示默认保留所有样本
    mask[remove_indices] = False  # 将需要移除的样本对应位置设为 False，表示这些样本将被过滤掉

    # 使用掩码筛选各张量，删除对应行
    input_ids = batch["input_ids"][mask]  # 根据布尔掩码筛选 input_ids 张量，保留未完成样本对应的行
    position_ids = batch["position_ids"][mask]
    attention_mask = batch["attention_mask"][mask]
    responses = [
        r 
        for i, r in enumerate(batch["responses"])  # 根据布尔掩码筛选 responses 列表，保留未完成样本对应的元素
        if i not in remove_indices
    ]
    tokens_remaining = [
        v 
        for i, v in enumerate(batch["tokens_remaining"])
        if i not in remove_indices
    ]

    past_key_values = batch["past_key_values"]
    new_past_key_values = []  # 存储过滤后的 past_key_values 列表，每个元素是一个 (k, v) 元组，k 和 v 都是根据掩码筛选后的张量
    for i in range(len(past_key_values)):
        k, v = past_key_values[i]
        k = k[mask]  # 根据布尔掩码筛选 k 张量，保留未完成样本对应的行
        v = v[mask]
        new_past_key_values.append((k, v))
    past_key_values = new_past_key_values
    
    if input_ids.size(0) > 0:
        # 为减少在左侧填充 token 上的无效计算，
        # 将 attention_mask 与 past_key_values 左截断到当前批次所需最短偏移。
        # 通过统计每行前导 0 数量并取最小值，得到可安全截断的偏移量。
        # 使用 cumprod 可在遇到第一个 1 后停止累计。
        zero_mask = attention_mask == 0
        cumprod = zero_mask.cumprod(dim=1)  # 计算每行前导 0 的累计积，直到遇到第一个 1 后停止累计，得到每行前导 0 的数量
        leading_zeros_count = cumprod.sum(dim=1)  # 统计每行前导 0 的数量，得到一个包含每行前导 0 数量的张量
        min_leading_zeros = torch.min(leading_zeros_count)
        truncation_offset = min_leading_zeros.item()  # 将最小前导 0 数量转换为 Python 整数，作为截断偏移量

        # 执行左截断
        attention_mask = attention_mask[:, truncation_offset:]
        past_key_values = past_key_values
        new_past_key_values = []
        for i in range(len(past_key_values)):
            k, v = past_key_values[i]
            k = k[:, :, truncation_offset:, :]
            v = v[:, :, truncation_offset:, :]
            new_past_key_values.append((k, v))
        past_key_values = new_past_key_values
    
    # 返回过滤并裁剪后的新批次，以及被移除样本下标
    return {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "attention_mask": attention_mask,
        "past_key_values": past_key_values,
        "responses": responses,
        "tokens_remaining": tokens_remaining,
    }, remove_indices


def generate_batch_tokens_with_past(inputs):
    # 批量执行一步前向推理，返回每条样本的下一个 token 与 KV 缓存
    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    last_logits = logits[:, -1, :]  # 获取每条样本最后一个位置的 logits，形状为 [batch_size, vocab_size]
    next_token_ids = last_logits.argmax(dim=1)
    return next_token_ids, outputs.past_key_values


