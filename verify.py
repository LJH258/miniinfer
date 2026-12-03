"""
verify.py —— 分 6 级验证你的 miniinfer_first 实现

用法（在 miniinfer 目录下）：
    python verify.py                                   # 只跑第 1-2 级（不需要模型）
    python verify.py --model ./models/Qwen3-0.6B       # 全跑
    python verify.py --model ./models/Qwen3-0.6B --max-tokens 8

设计原则：从最小的单元往上验，前面失败就别浪费时间跑后面。
    第 1 级：RoPE 的三条不变量            —— 不需要模型
    第 2 级：attention 的形状/因果性/独立性 —— 不需要模型
    第 3 级：权重文件与张量形状            —— 需要权重
    第 4 级：MLP 是否逐 token 独立         —— 需要权重
    第 5 级：完整 forward 与数值健康度     —— 需要权重 + tokenizer
    第 6 级：和 HF 逐 token 对比           —— 最慢

注意：本脚本只依赖你文件里的 apply_rope / attention / mlp / forward 等主函数，
不要求你额外写测试函数。
"""

import argparse
import sys
from pathlib import Path

# Windows 下如果输出被管道/重定向（不是直接打在终端上），Python 会用 GBK 编码，
# 遇到 ✅ 这种字符直接抛 UnicodeEncodeError。这里只在非 tty 时强制 UTF-8。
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
# 第 1 级：RoPE 的三条不变量（自己测，不依赖你文件里的测试函数）
# ============================================================

def check_rope(m, torch):
    hd, theta, heads = 16, 1_000_000.0, 2
    torch.manual_seed(0)
    q = torch.randn(1, 8, heads, hd)
    k = torch.randn(1, 8, heads, hd)

    # ① 位置 0 不旋转
    q0, _ = m.apply_rope(q, k, torch.zeros(8, dtype=torch.long), hd, theta)
    d0 = (q0 - q).abs().max().item()
    if d0 < 1e-6:
        ok(f"位置 0 是恒等变换（最大差 {d0:.1e}）")
    else:
        bad(f"位置 0 应该不旋转，实际差了 {d0:.3e}：检查 freqs 是不是乘了 positions")

    # ② 旋转不改变长度
    pos = torch.arange(8)
    q1, k1 = m.apply_rope(q, k, pos, hd, theta)
    dn = (q1.norm(dim=-1) - q.norm(dim=-1)).abs().max().item()
    if dn < 1e-5:
        ok(f"旋转后向量长度不变（最大差 {dn:.1e}）")
    else:
        bad(f"长度变了 {dn:.3e}：cos²+sin² 应该等于 1，检查 rotate_half 的符号")

    # ③ 整体平移位置，点积必须不变（这才是 RoPE 存在的理由）
    q2, k2 = m.apply_rope(q, k, pos + 100, hd, theta)

    def dot(a, b, i, j):
        return (a[0, i, 0] * b[0, j, 0]).sum().item()

    worst = max(abs(dot(q1, k1, i, j) - dot(q2, k2, i, j))
                for i, j in [(0, 0), (3, 1), (7, 2)])
    if worst < 1e-4:
        ok(f"q·k 只依赖相对距离（平移 100 位后差 {worst:.1e}）")
    else:
        bad(f"平移后点积变了 {worst:.3e}：cos/sin 的频率或拼接方式不对")

    # ④ 形状不变
    if tuple(q1.shape) == tuple(q.shape):
        ok(f"形状不变 {tuple(q1.shape)}")
    else:
        bad(f"形状变了：{tuple(q.shape)} -> {tuple(q1.shape)}")


# ============================================================
# 第 2 级：attention 的接线是否正确（用假权重，不依赖模型）
# ============================================================

def _fake_attn_inputs(torch):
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
    return hidden, cfg, sd, prefix


def check_attention(m, torch):
    hidden, cfg, sd, prefix = _fake_attn_inputs(torch)
    B, L = 1, 6
    torch.manual_seed(2)
    h = torch.randn(B, L, hidden)
    pos = torch.arange(L)

    with torch.no_grad():
        out = m.attention(h, sd, cfg, prefix, pos, B, L)

    # ① 形状回到 [B, L, hidden]
    if tuple(out.shape) == (B, L, hidden):
        ok(f"输出形状正确 {tuple(out.shape)}")
    else:
        bad(f"输出形状错：期望 {(B, L, hidden)}，实际 {tuple(out.shape)}")

    # ② 数值健康
    if torch.isfinite(out).all():
        ok(f"没有 NaN/Inf，范围 [{out.min():.3f}, {out.max():.3f}]")
    else:
        bad("输出里有 NaN/Inf：检查 softmax 之前的 mask 是否用了 -inf 而不是一个很小的数")

    # ③ 因果性 ← 最关键的一条
    #    改掉第 4 个 token 的输入，前 4 个位置的输出必须一个字都不变
    h2 = h.clone()
    h2[0, 4] += 100.0
    with torch.no_grad():
        out2 = m.attention(h2, sd, cfg, prefix, pos, B, L)
    early = (out[:, :4] - out2[:, :4]).abs().max().item()
    late = (out[:, 4:] - out2[:, 4:]).abs().max().item()
    if early < 1e-6 and late > 1e-3:
        ok(f"因果性正确（前 4 位差 {early:.1e}，后 2 位差 {late:.1e}）")
    elif early >= 1e-6:
        bad(f"因果性错了！改了第 4 个 token，前面也变了（差 {early:.3e}）。"
            f"绝大多数情况是 mask 方向反了：应该屏蔽【上三角】，用 triu(diagonal=1)")
    else:
        bad(f"改了第 4 个 token 但后面没变化（差 {late:.3e}），mask 可能屏蔽过头了")

    # ④ batch 独立性：单独算 vs 拼成 batch 一起算，结果必须一样
    torch.manual_seed(3)
    hb = torch.randn(1, L, hidden)
    with torch.no_grad():
        out_a = m.attention(h, sd, cfg, prefix, pos, 1, L)
        out_b = m.attention(hb, sd, cfg, prefix, pos, 1, L)
        out_both = m.attention(torch.cat([h, hb], 0), sd, cfg, prefix, pos, 2, L)
    d1 = (out_both[0:1] - out_a).abs().max().item()
    d2 = (out_both[1:2] - out_b).abs().max().item()
    if max(d1, d2) < 1e-6:
        ok(f"batch 之间互不影响（差 {max(d1, d2):.1e}）")
    else:
        bad(f"batch 之间串味了（差 {max(d1, d2):.3e}）：检查 reshape/transpose 的维度顺序")


# ============================================================
# 主流程
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="本地模型目录；不给就只跑第 1-2 级")
    ap.add_argument("--max-tokens", type=int, default=8, help="第 6 级对比时生成多少 token")
    args = ap.parse_args()

    try:
        import torch
    except ImportError:
        print(f"{FAIL} 没装 torch。先激活 venv 再跑：.\\\\.venv\\\\Scripts\\\\Activate.ps1")
        return 1

    try:
        import miniinfer_first as m
    except Exception as e:
        print(f"{FAIL} 导入 miniinfer_first 失败：{type(e).__name__}: {e}")
        return 1

    print(f"torch {torch.__version__}  |  cuda available = {torch.cuda.is_available()}")

    # ---------- 第 1 级 ----------
    stage(1, "RoPE 的三条不变量（不需要模型）")
    try:
        check_rope(m, torch)
    except NotImplementedError:
        bad("apply_rope 还是 TODO 状态"); return 1
    except Exception as e:
        bad(f"apply_rope 报错：{type(e).__name__}: {e}")
        import traceback; traceback.print_exc(); return 1

    # ---------- 第 2 级 ----------
    stage(2, "attention 的形状 / 因果性 / batch 独立性（用假权重，不需要模型）")
    try:
        check_attention(m, torch)
    except NotImplementedError:
        bad("attention 还是 TODO 状态"); return 1
    except Exception as e:
        bad(f"attention 报错：{type(e).__name__}: {e}")
        import traceback; traceback.print_exc(); return 1

    if _failed:
        print(f"\n{FAIL} 第 1-2 级有 {len(_failed)} 项没过，先修好再往下走。")
        return 1
    ok("第 1-2 级全部通过 —— 数学部分是对的")

    if args.model is None:
        print("\n（没给 --model，跳过第 3-6 级）")
        print("下一步：下模型后跑 python verify.py --model .\\models\\Qwen3-0.6B")
        return 0

    # ---------- 第 3 级 ----------
    stage(3, "模型文件在不在 / 权重形状对不对")
    model_dir = Path(args.model)
    if not (model_dir / "config.json").exists():
        bad(f"{model_dir} 下没有 config.json —— 模型还没下")
        print("\n  下载命令：")
        print(f"    modelscope download --model Qwen/Qwen3-0.6B --local_dir {model_dir}")
        return 1

    cfg = m.load_config(str(model_dir))
    try:
        sd = m.load_weights(str(model_dir))
    except Exception as e:
        bad(f"权重读取失败：{e}"); return 1

    hidden = cfg["hidden_size"]
    nq = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    inter = cfg["intermediate_size"]
    vocab = cfg["vocab_size"]

    print(f"  hidden={hidden}  n_q={nq}  n_kv={nkv}  head_dim={hd}")
    print(f"  intermediate={inter}  layers={cfg['num_hidden_layers']}  vocab={vocab}")
    print(f"  tie_word_embeddings={cfg.get('tie_word_embeddings')}  "
          f"rope_theta={cfg.get('rope_theta')}  eps={cfg.get('rms_norm_eps')}")
    print(f"  ⚠️ hidden/n_q = {hidden // nq}，而 head_dim = {hd} —— 不一样是正常的")

    expect = {
        "model.embed_tokens.weight": (vocab, hidden),
        "model.layers.0.input_layernorm.weight": (hidden,),
        "model.layers.0.self_attn.q_proj.weight": (nq * hd, hidden),
        "model.layers.0.self_attn.k_proj.weight": (nkv * hd, hidden),
        "model.layers.0.self_attn.v_proj.weight": (nkv * hd, hidden),
        "model.layers.0.self_attn.o_proj.weight": (hidden, nq * hd),
        "model.layers.0.post_attention_layernorm.weight": (hidden,),
        "model.norm.weight": (hidden,),
    }
    for name, shape in expect.items():
        if name not in sd:
            bad(f"缺少 {name}"); continue
        got = tuple(sd[name].shape)
        if got == shape:
            ok(f"{name:50s} {got}")
        else:
            bad(f"{name:50s} 期望{shape} 实际{got}")

    # q_norm / k_norm 与 mlp 的权重，允许是合并版
    for name in ["q_norm.weight", "k_norm.weight"]:
        key = "model.layers.0.self_attn." + name
        if key in sd:
            ok(f"{key:50s} {tuple(sd[key].shape)}")
        else:
            bad(f"缺少 {key}（Qwen3 必须有，形状应为 ({hd},)）")

    mlp_keys = ["gate_proj", "up_proj", "down_proj"]
    if any(f"model.layers.0.mlp.{k}.weight" in sd for k in mlp_keys):
        for k in mlp_keys:
            key = f"model.layers.0.mlp.{k}.weight"
            if key in sd:
                ok(f"{key:50s} {tuple(sd[key].shape)}")
            else:
                bad(f"缺少 {key}")
    elif "model.layers.0.mlp.gate_up_proj.weight" in sd:
        ok("MLP 是合并版 gate_up_proj（记得用 chunk 拆成 gate/up）")
    else:
        bad("找不到 MLP 权重")

    has_lm = "lm_head.weight" in sd
    tied = bool(cfg.get("tie_word_embeddings", False))
    print(f"\n  有 lm_head.weight = {has_lm} ；config.tie_word_embeddings = {tied}")
    if (not tied) and (not has_lm):
        bad("config 说没 tie，但也没 lm_head.weight —— 会 KeyError")
    else:
        ok("lm_head 的处理方式和 config 一致")

    if _failed:
        print("\n  形状有问题，先别往下跑。")
        return 1

    # ---------- 第 4 级 ----------
    stage(4, "MLP 是否逐 token 独立（用真实权重）")
    try:
        with torch.no_grad():
            h4 = torch.randn(1, 5, hidden, dtype=torch.float32)
            all_out = m.mlp(h4, sd, cfg, "model.layers.0.mlp.")
            one_out = m.mlp(h4[:, 2:3, :], sd, cfg, "model.layers.0.mlp.")
        d = (all_out[:, 2:3, :] - one_out).abs().max().item()
        print(f"  最大差值 = {d:.3e}   (应该是 0)")
        if d < 1e-6:
            ok("MLP 没有跨 token 混合")
        else:
            bad("MLP 受别的 token 影响了：检查有没有误用 mean/sum")
    except Exception as e:
        bad(f"mlp 报错：{type(e).__name__}: {e}")
        import traceback; traceback.print_exc(); return 1

    # ---------- 第 5 级 ----------
    stage(5, "完整 forward 跑一次（看形状和数值是否健康）")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    ids = tok("你好，请介绍一下你自己", return_tensors="pt").input_ids
    print(f"  prompt -> {tuple(ids.shape)} 个 token")

    try:
        with torch.no_grad():
            logits = m.forward(ids, sd, cfg, torch.arange(ids.shape[1]))
    except Exception as e:
        bad(f"forward 报错：{type(e).__name__}: {e}")
        import traceback; traceback.print_exc(); return 1

    print(f"  logits -> {tuple(logits.shape)}  期望 (1, {ids.shape[1]}, {vocab})")
    if tuple(logits.shape) != (1, ids.shape[1], vocab):
        bad("logits 形状不对，检查最后 lm_head 的维度")
        return 1
    ok("logits 形状正确")

    mx = logits.max().item()
    if not torch.isfinite(logits).all() or abs(mx) > 500:
        bad(f"logits 数值异常（max={mx}）：多半是 rope_theta 写错成 10000，或 eps 不对")
    else:
        nxt = logits[0, -1].argmax().item()
        print(f"  logits 范围 [{logits.min():.2f}, {mx:.2f}]")
        print(f"  最后一个位置最高分的 token = {nxt} -> {tok.decode([nxt])!r}")
        ok("数值健康")

    # ---------- 第 6 级 ----------
    stage(6, "和 HF 逐 token 对比")
    print(f"  生成 {args.max_tokens} 个 token（CPU 上要几十秒，耐心等）")
    try:
        m.compare_with_hf(str(model_dir), "你好，请介绍一下你自己", args.max_tokens)
    except Exception as e:
        bad(f"对比过程报错：{type(e).__name__}: {e}")
        import traceback; traceback.print_exc()

    # ---------- 总结 ----------
    print(f"\n{'=' * 64}")
    if _failed:
        print(f"{FAIL} 有 {len(_failed)} 项没过：")
        for f in _failed:
            print(f"   - {f}")
        return 1
    print(f"{PASS} 六级全部通过 —— 阶段 1 完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
