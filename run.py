import argparse
from miniinfer import Engine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="你好，介绍一下你自己")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--no-cache", action="store_true", help="关掉 KV cache 跑对照组")

    # ← 新增
    ap.add_argument("--kv", choices=["contiguous", "paged"], default="contiguous",
                    help="KV cache 后端：contiguous=线性预分配，paged=分页块表")

    args = ap.parse_args()

    llm = Engine(
        args.model,
        max_len=args.max_len,
        use_cache=not args.no_cache,
        kv_backend=args.kv,          # ← 透传
    )
    llm.generate(args.prompt, args.max_tokens)


if __name__ == "__main__":
    main()