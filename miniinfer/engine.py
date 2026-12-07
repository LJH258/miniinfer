import time
import torch
from transformers import AutoTokenizer

from .model import Qwen3Model
from .cache import KVCache
from .sampler import Sampler
from .paged_cache import PagedCache

class Engine:
    """门面：外面只需要 Engine(model_dir).generate(prompt)"""

    def __init__(self, model_dir, max_len=2048, dtype=torch.float32, 
                 use_cache=True,kv_backend="contiguous",block_size=16):
        self.model = Qwen3Model(model_dir, dtype)
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.sampler = Sampler()

        eos = self.model.cfg["eos_token_id"]
        self.eos_ids = {eos} if isinstance(eos, int) else set(eos)

        self.max_len = max_len
        self.use_cache = use_cache
        self.kv_backend = kv_backend
        self.block_size = block_size
        self.cache = None
        if use_cache:
            if self.kv_backend == "contiguous":
                self.cache = KVCache(
                    n_layers=self.model.n_layers,
                    max_len=max_len,
                    n_kv_head=self.model.n_kv_head,
                    head_dim=self.model.head_dim,
                    dtype=dtype,
                )
            elif self.kv_backend == "paged":
                self.cache = PagedCache(
                    n_layers=self.model.n_layers,
                    max_len=max_len,
                    n_kv_head=self.model.n_kv_head,
                    head_dim=self.model.head_dim,
                    dtype=dtype,
                    block_size=block_size,
                )

    @torch.no_grad()
    def generate(self, prompt, max_tokens=64):
        ids = self.tok(prompt, return_tensors="pt").input_ids
        prompt_len = ids.shape[1]
        if prompt_len + max_tokens > self.max_len:
            raise ValueError(f"prompt+max_tokens 超过 max_len({self.max_len})")

        t0 = time.time()
        out_ids = []

        if self.use_cache:
            # ---- prefill ----
            self.cache.reset()
            logits = self.model.forward(ids, torch.arange(prompt_len), self.cache, 0)
            ttft = time.time() - t0

            cur = self.sampler(logits[:, -1, :])
            out_ids.append(cur.item())

            # ---- decode ----
            for _ in range(max_tokens - 1):
                if out_ids[-1] in self.eos_ids:
                    break
                pos = self.cache.length                     # 绝对位置
                logits = self.model.forward(
                    cur, torch.tensor([pos]), self.cache, pos
                )
                cur = self.sampler(logits[:, -1, :])
                out_ids.append(cur.item())
        else:
            # ---- 对照：每步全量重算 ----
            cur_ids = ids
            for _ in range(max_tokens):
                logits = self.model.forward(cur_ids, torch.arange(cur_ids.shape[1]))
                nxt = self.sampler(logits[:, -1, :])
                cur_ids = torch.cat([cur_ids, nxt], dim=1)
                out_ids.append(nxt.item())
                if out_ids[-1] in self.eos_ids:
                    break
            ttft = None

        total = time.time() - t0
        text = self.tok.decode(out_ids, skip_special_tokens=True)

        print("\n" + "─" * 60)
        print(text)
        print("─" * 60)
        tag = f"cache({self.cache.nbytes()/1024/1024:.0f}MB)" if self.use_cache else "no-cache"
        ttft_s = f"{ttft*1000:.1f}" if ttft is not None else "—"
        print(f"[{tag}] prompt {prompt_len} tok | 生成 {len(out_ids)} tok | "
              f"TTFT {ttft_s} ms | 总 {total*1000:.1f} ms | "
              f"{len(out_ids)/total:.2f} tok/s")

        return text