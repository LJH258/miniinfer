import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer  # 唯一允许的 transformers 导入

def load_config(model_dir: str) -> dict:
    with open(Path(model_dir) / "config.json", "r", encoding="utf-8") as f:
        return json.load(f)

def load_weights(model_dir: str, dtype: torch.dtype = torch.float32) -> dict:
    """返回 {tensor_name: tensor}，已搬到 dtype。支持单文件与分片两种布局。"""
    model_dir = Path(model_dir)

    single = model_dir / "model.safetensors"
    if single.exists():
        sd = load_file(str(single), device="cpu")
    else:
        index = model_dir / "model.safetensors.index.json"
        if not index.exists():
            raise FileNotFoundError(f"没找到 safetensors 权重，检查路径: {model_dir}")
        with open(index, encoding="utf-8") as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
        sd = {}
        for name in shards:
            sd.update(load_file(str(model_dir / name), device="cpu"))
        print(f"[load] 分片 {len(shards)} 个，共 {len(sd)} 个 tensor")

    return {k: v.to(dtype) for k, v in sd.items()}

def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """
    x: [..., hidden]
    w: [hidden]
    注意：归一化在 float32 里做，再转回原 dtype —— 这是 bf16 下数值稳定的关键
    """
    dtype = x.dtype
    x = x.float()
    var = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(var + eps)
    return (x * w.float()).to(dtype)

def apply_rope(q, k, positions, head_dim: int, theta: float):
    """
    q: [B, L, n_q_head,  head_dim]
    k: [B, L, n_kv_head, head_dim]
    positions: [L]，当前这段 token 的【绝对位置】。无 cache 时就是 arange(L)。
    """
    assert positions.shape[0] == q.shape[1],"positions 长度必须等于 q 的序列长度"
    dtype = q.dtype
    device = q.device

    # 每个维度对应的角速度
    inv_freq = 1.0/(theta ** (torch.arange(0,head_dim,2,device=device).float()/head_dim))

    # 计算每个位置需要转多少弧度 位置×角速度
    freqs = positions.to(device).float()[:,None] * inv_freq[None,:] # [L,head_dim/2]

    # 复制一遍接在后面，拼成 head_dim 维
    emb = torch.cat([freqs,freqs],dim=-1) # [L,head_dim]

    # 计算cosθ和sinθ
    """
    因为这个emb只是角度
    而最后的公式是：x' = x·cosθ - y·sinθ
                   y' = y·cosθ + x·sinθ  
    """
    cos = emb.cos().to(dtype)[None,:,None,:]    # [1,L,1,head_dim]
    sin = emb.sin().to(dtype)[None,:,None,:]

    # 把后半搬到前面并且取负
    """
    q            = [x0, x1, ..., x63 | x64, x65, ..., x127]
    rotate_half  = [-x64, -x65, ..., -x127 | x0, x1, ..., x63]
                    └── 后半取负 ──┘        └── 前半原样 ──┘
    """
    def rotate_half(x):
        x1 = x[..., : head_dim // 2]
        x2 = x[..., head_dim // 2 :]
        return torch.cat([-x2, x1], dim=-1)

    # 最后计算这个qk
    q_out = q * cos + rotate_half(q) * sin
    k_out = k * cos + rotate_half(k) * sin
    return q_out,k_out

def attention(h, sd, cfg, prefix, positions, B, L):
    # 从config 里面取参数
    n_q = cfg["num_attention_heads"]    # q头
    n_kv = cfg["num_key_value_heads"]   # kv头
    head_dim = cfg["head_dim"]
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]
    q_proj_weight = sd[prefix + "q_proj.weight"]
    k_proj_weight = sd[prefix + "k_proj.weight"]
    v_proj_weight = sd[prefix + "v_proj.weight"]
    o_proj_weight = sd[prefix + "o_proj.weight"]
    q_norm_weight = sd[prefix + "q_norm.weight"]
    k_norm_weight = sd[prefix + "k_norm.weight"]

    # 1:计算qkv
    q = h @ q_proj_weight.T     # [B,L,2048]
    k = h @ k_proj_weight.T     # [B,L,1024]
    v = h @ v_proj_weight.T     # [B,L,1024]

    # 2：拆头
    q = q.view(B,L,n_q,head_dim)    #[B,L,n_q,head_dim]
    k = k.view(B,L,n_kv,head_dim)   #[B,L,n_kv,head_dim]
    v = v.view(B,L,n_kv,head_dim)   #[B,L,n_kv,head_dim]

    # 3：对qk按照head_dim 进行归一化
    q = rms_norm(q,q_norm_weight,eps)
    k = rms_norm(k,k_norm_weight,eps)

    # 4：加位置信息
    q,k = apply_rope(q,k,positions,head_dim,theta)

    # 5:GQA :kv各复制n_reps份
    n_reps = n_q // n_kv
    if n_reps > 1:
        k = k.repeat_interleave(n_reps, dim=2)  #[B,L,n_q,head_dim]
        v = v.repeat_interleave(n_reps, dim=2)  #[B,L,n_q,head_dim]

    # 6：换轴
    q = q.transpose(1,2)    #[B,n_q,L,head_dim]
    k = k.transpose(1,2)
    v = v.transpose(1,2)

    # 7. 打分 → 屏蔽 → softmax → 加权求和
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)   # [B, n_q, L, head_dim]

    # 8：合头 + 输出投影
    out = out.transpose(1,2).reshape(B,L,n_q*head_dim)
    out = out @ o_proj_weight.T     #[B,L,hidden]
    return out

def mlp(h, sd, cfg, prefix):
    """
    h: [B, L, hidden] -> [B, L, hidden]

    SwiGLU 的写法:
        gate = h @ W_gate.T          # [B, L, intermediate]
        up   = h @ W_up.T            # [B, L, intermediate]
        act  = silu(gate) * up       # 逐元素
        out  = act @ W_down.T        # [B, L, hidden]
    """
    # 从配置中把权重矩阵取出来
    gate_proj_weight = sd[prefix + "gate_proj.weight"].T
    up_proj_weight = sd[prefix + "up_proj.weight"].T
    down_proj_weight = sd[prefix + "down_proj.weight"].T

    # 升维
    gate = h @ gate_proj_weight     #[B,L,intermediate] 这里的intermediate是3072
    up = h @ up_proj_weight         #[B,L,intermediate] 这里的intermediate是3072 

    # gate过激活函数
    gate = F.silu(gate)

    # 门控相乘
    h = gate * up

    # 降维
    out = h @ down_proj_weight      # [B,L,hidden_dim]

    return out

def forward(input_ids, sd, cfg, positions, collect_layers=False):
    # 从配置中取出参数
    eps = cfg["rms_norm_eps"]
    n_layers = cfg["num_hidden_layers"]
    B,L = input_ids.shape
    embed_tokens_weight = sd["model.embed_tokens.weight"]

    # 查表 input_ids -> 向量
    h = embed_tokens_weight[input_ids]
    layers_out = []         # 保存每一层的输出

    # 2:过n_layers 层
    for i in range(n_layers):
        p = f"model.layers.{i}."
    #   2.1:注意力子层 ：先归一化 -> Attention ——> 加回原来的h （残差连接）
        h = h + attention(
            rms_norm(h,sd[p + "input_layernorm.weight"],eps),
            sd,cfg,p+"self_attn.",positions,B,L
        )
    #   2.2:MLP子层：先归一化->MLP -> 残差连接
        h = h + mlp(
            rms_norm(h,sd[p + "post_attention_layernorm.weight"],eps),
            sd,cfg,p+"mlp."
        )
        if collect_layers:
            layers_out.append(h)

    # 3：final归一化
    h = rms_norm(h,sd["model.norm.weight"],eps)
    # 4：lm_head:把词表变成词表大小的打分
    # 先看 tie_word_embeddings：true 时没有独立的 lm_head 权重，直接复用词嵌入 有些模型最后的打分词表和之前的词嵌入表是一个东西
    if cfg.get("tie_word_embeddings",False):
        lm_w = embed_tokens_weight      # [vocab,hidden]
    else:
        lm_w = sd["lm_head.weight"] 
    logits = h @ lm_w.T                 # [B,L,vocab] 获得了每个词的打分表
    return (logits,layers_out) if collect_layers else logits # 判断是否需要传出这个每一层的输出（作用是来检查）

@torch.no_grad()
def greedy_generate(model_dir, prompt, max_tokens=64, dtype=torch.float32):
    cfg = load_config(model_dir)
    sd = load_weights(model_dir, dtype)
    tok = AutoTokenizer.from_pretrained(model_dir)

    ids = tok(prompt, return_tensors="pt").input_ids
    prompt_len = ids.shape[1]
    eos_ids = {cfg["eos_token_id"]} if isinstance(cfg["eos_token_id"], int) else set(cfg["eos_token_id"])

    t0 = time.time()
    first_token_time = None

    for step in range(max_tokens):
        # 无 cache：每步都把整段重算一遍（O(n^2)，但正确性优先）
        positions = torch.arange(ids.shape[1])
        logits = forward(ids, sd, cfg, positions)
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=1)

        if first_token_time is None:
            first_token_time = time.time() - t0
        if next_id.item() in eos_ids:
            break

    total = time.time() - t0
    n_new = ids.shape[1] - prompt_len
    text = tok.decode(ids[0, prompt_len:], skip_special_tokens=True)

    print("\n" + "─" * 60)
    print(text)
    print("─" * 60)
    print(f"prompt {prompt_len} tok | 生成 {n_new} tok | TTFT {first_token_time*1000:.1f} ms | "
          f"总 {total*1000:.1f} ms | {n_new/total:.1f} tok/s")
    return ids

def compare_with_hf(model_dir, prompt, max_tokens=32):
    import gc

    from transformers import AutoModelForCausalLM  # 只在这一个函数里出现

    cfg = load_config(model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir)
    ids = tok(prompt, return_tensors="pt").input_ids

    # 第一步：让 HF 出答案，然后立刻把它从内存里赶走
    # （两份 fp32 权重同时留在内存里是 4.5 GB，小内存机器会卡）
    ref = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32).eval()
    with torch.no_grad():
        out = ref.generate(ids, max_new_tokens=max_tokens, do_sample=False,
                           pad_token_id=cfg.get("eos_token_id"))
        ref_ids = out[0, ids.shape[1]:].tolist()
    del ref
    gc.collect()

    # 第二步：再用你自己的实现算一遍
    sd = load_weights(model_dir, torch.float32)
    mine_ids = []
    with torch.no_grad():
        cur = ids.clone()
        for _ in range(max_tokens):
            positions = torch.arange(cur.shape[1])
            logits = forward(cur, sd, cfg, positions)
            nxt = logits[:, -1, :].argmax(-1, keepdim=True)
            mine_ids.append(nxt.item())
            cur = torch.cat([cur, nxt], dim=1)

    n = min(len(ref_ids), len(mine_ids))
    match = sum(1 for i in range(n) if ref_ids[i] == mine_ids[i])
    print(f"\n[对齐] 前 {n} 个 token 一致 {match} 个  ({match/n*100:.1f}%)")
    if match < n:
        for i in range(n):
            if ref_ids[i] != mine_ids[i]:
                print(f"  首个分叉在第 {i} 位: HF={ref_ids[i]} 我={mine_ids[i]}")
                print(f"  HF  上下文: {tok.decode(ref_ids[:i+1])!r}")
                print(f"  我的上下文: {tok.decode(mine_ids[:i+1])!r}")
                break
    else:
        print("  ✅ 逐 token 完全一致")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="本地模型目录，如 ./models/Qwen3-0.6B")
    ap.add_argument("--prompt", default="你好，介绍一下你自己")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--compare-hf", action="store_true", help="用 HF 当参考答案逐 token 对比")
    args = ap.parse_args()

    if args.compare_hf:
        compare_with_hf(args.model, args.prompt, args.max_tokens)
    else:
        greedy_generate(args.model, args.prompt, args.max_tokens)


if __name__ == "__main__":
    main()
