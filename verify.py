"""
verify.py —— 分 8 级验证 miniinfer（类结构版）

用法：
    python verify.py                                    # 只跑第 1-2 级（不需要模型）
    python verify.py --model ./models/Qwen3-0.6B        # 全跑
    python verify.py --model ./models/Qwen3-0.6B --max-tokens 8

设计原则：从最小的单元往上验，前面失败就别浪费时间跑后面。
    1  RoPE 三条不变量            不需要模型
    2  attention 三性质           不需要模型（假权重）
    3  权重形状                   需要权重
    4  MLP 逐 token 独立          需要权重
    5  完整 forward               需要模型
    6  KV cache 等价性            需要模型  ← 阶段 2 的核心验收
    7  和 HF 逐 token 对比         最慢
    8  PagedAttention 逐位等价     需要模型  ← 阶段 3(M2) 的核心验收
"""

import argparse
import gc
import sys
from pathlib import Path

# Windows 下输出被管道重定向时 Python 会用 GBK，遇到 emoji 直接抛 UnicodeEncodeError
if not sys.stdout.isatty():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PASS, FAIL = "✅", "❌"
_failed = []


def stage(n, title):
    print(f"\n{'=' * 64}\n[第 {n} 级] {title}\n{'=' * 64}")


def ok(msg):
    print(f"  {PASS} {msg}")


def bad(msg):
    print(f"  {FAIL} {msg}")
    _failed.append(msg)


# ============================================================
# 第 1 级：RoPE 的三条不变量
# ============================================================
def check_rope(torch, apply_rope):
    hd, theta, heads = 16, 1_000_000.0, 2
    torch.manual_seed(0)
    q = torch.randn(1, 8, heads, hd)
    k = torch.randn(1, 8, heads, hd)

    q0, _ = apply_rope(q, k, torch.zeros(8, dtype=torch.long), hd, theta)
    d0 = (q0 - q).abs().max().item()
    if d0 < 1e-6:
        ok(f"位置 0 是恒等变换（最大差 {d0:.1e}）")
    else:
        bad(f"位置 0 应该不旋转，实际差了 {d0:.3e}：检查 freqs 是否乘了 positions")

    pos = torch.arange(8)
    q1, k1 = apply_rope(q, k, pos, hd, theta)
    dn = (q1.norm(dim=-1) - q.norm(dim=-1)).abs().max().item()
    if dn < 1e-5:
        ok(f"旋转后长度不变（最大差 {dn:.1e}）")
    else:
        bad(f"长度变了 {dn:.3e}：rotate_half 的负号可能漏了")

    q2, k2 = apply_rope(q, k, pos + 100, hd, theta)

    def dot(a, b, i, j):
        return (a[0, i, 0] * b[0, j, 0]).sum().item()

    worst = max(abs(dot(q1, k1, i, j) - dot(q2, k2, i, j))
                for i, j in [(0, 0), (3, 1), (7, 2)])
    if worst < 1e-4:
        ok(f"q·k 只依赖相对距离（平移 100 位后差 {worst:.1e}）")
    else:
        bad(f"平移后点积变了 {worst:.3e}：频率公式或配对方式不对")

    if tuple(q1.shape) == tuple(q.shape):
        ok(f"形状不变 {tuple(q1.shape)}")
    else:
        bad(f"形状变了：{tuple(q.shape)} -> {tuple(q1.shape)}")


# ============================================================
# 第 2 级：attention 三性质（假权重）
# ============================================================
def _fake_attn(torch):
    hidden, n_q, n_kv, hd = 32, 4, 2, 8
    prefix = "model.layers.0.self_attn."
    cfg = {
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "head_dim": hd,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    }
    torch.manual_seed(1)
    sd = {
        prefix + "q_proj.weight": torch.randn(n_q * hd, hidden) * 0.1,
        prefix + "k_proj.weight": torch.randn(n_kv * hd, hidden) * 0.1,
        prefix + "v_proj.weight": torch.randn(n_kv * hd, hidden) * 0.1,
        prefix + "o_proj.weight": torch.randn(hidden, n_q * hd) * 0.1,
        prefix + "q_norm.weight": torch.ones(hd),
        prefix + "k_norm.weight": torch.ones(hd),
    }
    return hidden, cfg, sd


def check_attention(torch, Qwen3Attention):
    hidden, cfg, sd = _fake_attn(torch)
    attn = Qwen3Attention(cfg, sd, 0)
    B, L = 1, 6

    torch.manual_seed(2)
    h = torch.randn(B, L, hidden)
    pos = torch.arange(L)

    with torch.no_grad():
        out = attn.forward(h, pos)

    if tuple(out.shape) == (B, L, hidden):
        ok(f"输出形状正确 {tuple(out.shape)}")
    else:
        bad(f"输出形状错：期望 {(B, L, hidden)}，实际 {tuple(out.shape)}")

    if torch.isfinite(out).all():
        ok(f"没有 NaN/Inf，范围 [{out.min():.3f}, {out.max():.3f}]")
    else:
        bad("输出里有 NaN/Inf：检查 mask 是否用了 -inf")

    # 因果性：改第 4 个 token，前 4 个位置必须一个数都不变
    h2 = h.clone()
    h2[0, 4] += 100.0
    with torch.no_grad():
        out2 = attn.forward(h2, pos)
    early = (out[:, :4] - out2[:, :4]).abs().max().item()
    late = (out[:, 4:] - out2[:, 4:]).abs().max().item()
    if early < 1e-6 and late > 1e-3:
        ok(f"因果性正确（前 4 位差 {early:.1e}，后 2 位差 {late:.1e}）")
    elif early >= 1e-6:
        bad(f"因果性错了（前 4 位也变了 {early:.3e}）：mask 方向反了？")
    else:
        bad(f"后面也没变化（差 {late:.3e}）：mask 屏蔽过头了")

    # batch 独立性
    torch.manual_seed(3)
    hb = torch.randn(1, L, hidden)
    with torch.no_grad():
        out_a = attn.forward(h, pos)
        out_b = attn.forward(hb, pos)
        out_both = attn.forward(torch.cat([h, hb], 0), pos)
    d = max((out_both[0:1] - out_a).abs().max().item(),
            (out_both[1:2] - out_b).abs().max().item())
    if d < 1e-6:
        ok(f"batch 之间互不影响（差 {d:.1e}）")
    else:
        bad(f"batch 之间串味了（差 {d:.3e}）：检查 reshape/transpose")


# ============================================================
# 第 3 级：权重形状
# ============================================================
def check_shapes(model_dir, torch, load_config, load_weights):
    cfg = load_config(str(model_dir))
    sd = load_weights(str(model_dir))

    hidden = cfg["hidden_size"]
    nq = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    inter = cfg["intermediate_size"]
    vocab = cfg["vocab_size"]

    print(f"  hidden={hidden}  n_q={nq}  n_kv={nkv}  head_dim={hd}")
    print(f"  intermediate={inter}  layers={cfg['num_hidden_layers']}  vocab={vocab}")
    print(f"  tie={cfg.get('tie_word_embeddings')}  theta={cfg.get('rope_theta')}  "
          f"eps={cfg.get('rms_norm_eps')}")
    print(f"  ⚠️ hidden/n_q = {hidden // nq}，而 head_dim = {hd} —— 不一样是正常的")

    expect = {
        "model.embed_tokens.weight": (vocab, hidden),
        "model.layers.0.input_layernorm.weight": (hidden,),
        "model.layers.0.self_attn.q_proj.weight": (nq * hd, hidden),
        "model.layers.0.self_attn.k_proj.weight": (nkv * hd, hidden),
        "model.layers.0.self_attn.v_proj.weight": (nkv * hd, hidden),
        "model.layers.0.self_attn.o_proj.weight": (hidden, nq * hd),
        "model.layers.0.self_attn.q_norm.weight": (hd,),
        "model.layers.0.self_attn.k_norm.weight": (hd,),
        "model.layers.0.post_attention_layernorm.weight": (hidden,),
        "model.layers.0.mlp.gate_proj.weight": (inter, hidden),
        "model.layers.0.mlp.up_proj.weight": (inter, hidden),
        "model.layers.0.mlp.down_proj.weight": (hidden, inter),
        "model.norm.weight": (hidden,),
    }
    for name, shape in expect.items():
        if name not in sd:
            bad(f"缺少 {name}")
            continue
        got = tuple(sd[name].shape)
        if got == shape:
            ok(f"{name:50s} {got}")
        else:
            bad(f"{name:50s} 期望{shape} 实际{got}")

    has_lm = "lm_head.weight" in sd
    tied = bool(cfg.get("tie_word_embeddings", False))
    print(f"\n  有 lm_head.weight={has_lm}  config.tie={tied}")
    if (not tied) and (not has_lm):
        bad("config 说没 tie，但也没有 lm_head.weight")
    else:
        ok("lm_head 处理方式与 config 一致")

    del sd
    gc.collect()
    return cfg


# ============================================================
# 第 4 级：MLP 逐 token 独立
# ============================================================
def check_mlp_real(model_dir, cfg, torch, load_weights, Qwen3MLP):
    sd = load_weights(str(model_dir))
    hidden = cfg["hidden_size"]
    mlp = Qwen3MLP(cfg, sd, 0)

    torch.manual_seed(4)
    h = torch.randn(1, 5, hidden, dtype=torch.float32)
    with torch.no_grad():
        all_out = mlp.forward(h)
        one_out = mlp.forward(h[:, 2:3, :])
    d = (all_out[:, 2:3, :] - one_out).abs().max().item()
    print(f"  最大差值 = {d:.3e}   (应该是 0)")
    if d < 1e-6:
        ok("MLP 没有跨 token 混合")
    else:
        bad("MLP 受别的 token 影响了：检查有没有误用 mean/sum")

    del sd, mlp
    gc.collect()


# ============================================================
# 第 5 级：完整 forward
# ============================================================
def check_forward(model, model_dir, torch):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    ids = tok("你好，请介绍一下你自己", return_tensors="pt").input_ids
    vocab = model.cfg["vocab_size"]
    print(f"  prompt -> {tuple(ids.shape)} 个 token")

    with torch.no_grad():
        logits = model.forward(ids, torch.arange(ids.shape[1]))

    print(f"  logits -> {tuple(logits.shape)}  期望 (1, {ids.shape[1]}, {vocab})")
    if tuple(logits.shape) != (1, ids.shape[1], vocab):
        bad("logits 形状不对，检查 lm_head")
        return None

    ok("logits 形状正确")
    mx = logits.max().item()
    if not torch.isfinite(logits).all() or abs(mx) > 500:
        bad(f"logits 数值异常（max={mx}）：rope_theta 或 eps 写错了？")
    else:
        nxt = logits[0, -1].argmax().item()
        print(f"  logits 范围 [{logits.min():.2f}, {mx:.2f}]")
        print(f"  最后一个位置最高分的 token = {nxt} -> {tok.decode([nxt])!r}")
        ok("数值健康")
    return tok


# ============================================================
# 第 6 级：KV cache 等价性（阶段 2 的核心验收）
# ============================================================
def check_kv_cache(model, tok, torch, KVCache):
    ids = tok("你好，请介绍一下你自己", return_tensors="pt").input_ids
    n = ids.shape[1]
    split = 3                                   # 前 3 个走 prefill，后面逐字 decode

    # --- 路径 A：无 cache，一次算完，得到每个位置的 logits ---
    with torch.no_grad():
        full = model.forward(ids, torch.arange(n))          # [1, n, vocab]

    # --- 路径 B：prefill(3) 之后逐个 decode ---
    cache = KVCache(model.n_layers, 64, model.n_kv_head, model.head_dim)
    pieces = []
    with torch.no_grad():
        pre = model.forward(ids[:, :split], torch.arange(split), cache, 0)
        for i in range(split):
            pieces.append(pre[:, i:i + 1])
        if cache.length != split:
            bad(f"prefill 后 cache.length 应该是 {split}，实际 {cache.length}")
        for pos in range(split, n):
            lg = model.forward(ids[:, pos:pos + 1],
                               torch.tensor([pos]), cache, pos)
            pieces.append(lg)
    cached = torch.cat(pieces, dim=1)

    if cache.length != n:
        bad(f"decode 完 cache.length 应该是 {n}，实际 {cache.length}")

    if tuple(cached.shape) != tuple(full.shape):
        bad(f"logits 形状不一致：{tuple(full.shape)} vs {tuple(cached.shape)}")
        return

    diff = (full - cached).abs().max().item()
    print(f"  无 cache  vs  prefill({split})+decode({n - split})   最大差 = {diff:.3e}")
    if diff < 1e-4:
        ok("两条路径的 logits 完全一致 —— 缓存读写与 mask 都正确")
    else:
        bad(f"两条路径差 {diff:.3e}：优先怀疑 decode 的 positions 用了 0 而不是绝对位置")

    # 逐位置 argmax 也要一致
    a = full[0].argmax(-1).tolist()
    b = cached[0].argmax(-1).tolist()
    if a == b:
        ok(f"每个位置的最优 token 一致：{a}")
    else:
        bad(f"argmax 不一致：{a} vs {b}")

    # 容量统计能用
    mb = cache.nbytes() / 1024 / 1024
    ok(f"cache.nbytes() 可用：64 token 的缓存占 {mb:.2f} MB（fp32）")


# ============================================================
# 第 8 级：PagedAttention 与连续存储逐位等价
# ============================================================
def check_paged_vs_contiguous(model, tok, torch, KVCache, PagedCache,
                              steps=8, block_size=16, max_len=128):
    """分页只改"数据存在哪"，不改"数据怎么算"，
    所以两条路径的 logits 必须【bit 级相同】，不是 allclose。"""
    ids = tok("你好，请介绍一下你自己", return_tensors="pt").input_ids
    prompt_len = ids.shape[1]

    def run(cache):
        logits, toks = [], []
        with torch.no_grad():
            lg = model.forward(ids, torch.arange(prompt_len), cache, 0)
            logits.append(lg[:, -1:, :])
            cur = lg[:, -1, :].argmax(-1, keepdim=True)
            toks.append(cur.item())
            for _ in range(steps - 1):
                pos = cache.length
                lg = model.forward(cur, torch.tensor([pos]), cache, pos)
                logits.append(lg[:, -1:, :])
                cur = lg[:, -1, :].argmax(-1, keepdim=True)
                toks.append(cur.item())
        return torch.cat(logits, dim=1), toks

    lg_c, tok_c = run(KVCache(model.n_layers, max_len, model.n_kv_head, model.head_dim))
    paged = PagedCache(model.n_layers, max_len, model.n_kv_head, model.head_dim,
                       block_size=block_size)
    lg_p, tok_p = run(paged)

    print(f"  prompt {prompt_len} tok，各跑 {steps} 步 decode")
    if tok_c == tok_p:
        ok(f"token 序列完全一致：{tok_c[:4]}...")
    else:
        bad(f"token 不一致：\n      连续 {tok_c}\n      分页 {tok_p}")

    d = (lg_c - lg_p).abs().max().item()
    print(f"  logits 最大差 = {d:.3e}   (必须是 0.000e+00)")
    if d == 0.0:
        ok("分页与连续【逐位相同】—— gather 与页表映射都正确")
    elif d < 1e-4:
        bad(f"差 {d:.3e}：虽然很小但不是 0，说明数据搬运路径有问题")
    else:
        bad(f"差 {d:.3e}：页表或 locate 算错了")

    # 显存利用率对照
    m = paged.block_manager
    n = m.get_seq_len(0)
    nb = m.num_logical_blocks(0)
    u_paged = n / (nb * block_size) if nb else 0.0
    u_cont = n / max_len
    print(f"  用了 {nb} 块 × {block_size} = {nb * block_size} 个位置，存了 {n} 个 token")
    print(f"  分页利用率 {u_paged * 100:.1f}%   连续(max_len={max_len}) {u_cont * 100:.1f}%")
    if u_cont > 0 and u_paged / u_cont > 1:
        ok(f"显存利用率提升 {u_paged / u_cont:.1f} 倍")
    else:
        bad("分页利用率没有优于连续存储，检查块分配是否正常")


# ============================================================
# 第 7 级：和 HF 逐 token 对比
# ============================================================
def check_hf(model, model_dir, torch, max_tokens):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    ids = tok("你好，请介绍一下你自己", return_tensors="pt").input_ids

    print(f"  让 HF 先生成 {max_tokens} 个 token（考卷）")
    ref = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.float32
    ).eval()
    with torch.no_grad():
        out = ref.generate(ids, max_new_tokens=max_tokens, do_sample=False,
                           pad_token_id=model.cfg.get("eos_token_id"))
        ref_ids = out[0, ids.shape[1]:].tolist()
    del ref
    gc.collect()

    print("  再用自己的实现算一遍")
    mine_ids = []
    cur = ids
    with torch.no_grad():
        for _ in range(max_tokens):
            logits = model.forward(cur, torch.arange(cur.shape[1]))
            nxt = logits[:, -1, :].argmax(-1, keepdim=True)
            mine_ids.append(nxt.item())
            cur = torch.cat([cur, nxt], dim=1)

    n = min(len(ref_ids), len(mine_ids))
    match = sum(1 for i in range(n) if ref_ids[i] == mine_ids[i])
    print(f"\n  [对齐] 前 {n} 个 token 一致 {match} 个  ({match / n * 100:.1f}%)")
    if match == n:
        ok("逐 token 完全一致")
    else:
        for i in range(n):
            if ref_ids[i] != mine_ids[i]:
                bad(f"首个分叉在第 {i} 位: HF={ref_ids[i]} 我={mine_ids[i]}")
                print(f"    HF 上下文: {tok.decode(ref_ids[:i + 1])!r}")
                print(f"    我的上下文: {tok.decode(mine_ids[:i + 1])!r}")
                break


# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="本地模型目录；不给就只跑第 1-2 级")
    ap.add_argument("--max-tokens", type=int, default=8)
    args = ap.parse_args()

    try:
        import torch
    except ImportError:
        print(f"{FAIL} 没装 torch。先激活 venv")
        return 1

    try:
        from miniinfer import (load_config, load_weights, apply_rope, KVCache,
                               Qwen3Attention, Qwen3MLP, Qwen3Model)
    except Exception as e:
        print(f"{FAIL} 导入 miniinfer 失败：{type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return 1

    print(f"torch {torch.__version__}  |  cuda available = {torch.cuda.is_available()}")

    stage(1, "RoPE 三条不变量（不需要模型）")
    try:
        check_rope(torch, apply_rope)
    except Exception as e:
        bad(f"apply_rope 报错：{type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return 1

    stage(2, "attention 形状/因果性/batch 独立性（假权重，不需要模型）")
    try:
        check_attention(torch, Qwen3Attention)
    except Exception as e:
        bad(f"attention 报错：{type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return 1

    if _failed:
        print(f"\n{FAIL} 第 1-2 级有 {len(_failed)} 项没过，先修好再往下走。")
        return 1
    ok("第 1-2 级全部通过 —— 数学部分是对的")

    if args.model is None:
        print("\n（没给 --model，跳过第 3-7 级）")
        return 0

    model_dir = Path(args.model)
    if not (model_dir / "config.json").exists():
        bad(f"{model_dir} 下没有 config.json —— 模型还没下")
        return 1

    stage(3, "权重文件与张量形状")
    try:
        cfg = check_shapes(model_dir, torch, load_config, load_weights)
    except Exception as e:
        bad(f"读权重失败：{type(e).__name__}: {e}")
        return 1
    if _failed:
        print("\n  形状有问题，先别往下跑。")
        return 1

    stage(4, "MLP 是否逐 token 独立")
    check_mlp_real(model_dir, cfg, torch, load_weights, Qwen3MLP)

    stage(5, "完整 forward 跑一次")
    model = Qwen3Model(str(model_dir))
    tok = check_forward(model, model_dir, torch)
    if tok is None:
        return 1

    stage(6, "KV cache 等价性（阶段 2 核心验收）")
    try:
        check_kv_cache(model, tok, torch, KVCache)
    except Exception as e:
        bad(f"KV cache 检查报错：{type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()

    stage(7, "和 HF 逐 token 对比")
    try:
        check_hf(model, model_dir, torch, args.max_tokens)
    except Exception as e:
        bad(f"对比报错：{type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()

    stage(8, "PagedAttention 与连续存储逐位等价")
    try:
        from miniinfer.paged_cache import PagedCache
        check_paged_vs_contiguous(model, tok, torch, KVCache, PagedCache)
    except Exception as e:
        bad(f"分页检查报错：{type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()

    print(f"\n{'=' * 64}")
    if _failed:
        print(f"{FAIL} 有 {len(_failed)} 项没过：")
        for f in _failed:
            print(f"   - {f}")
        return 1
    print(f"{PASS} 八级全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
