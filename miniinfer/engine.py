import time
import torch
from transformers import AutoTokenizer

from .model import Qwen3Model
from .cache import KVCache
from .sampler import Sampler
from .paged_cache import PagedCache
from .scheduler import Scheduler
from .sequence import Sequence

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
        self.scheduler = None          
        # 0 号 seq 留给单请求路径（PagedCache.__init__ 里已经 alloc 了），批量从 1 开始
        self._seq_counter = 1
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
                self.scheduler = Scheduler(self.cache.block_manager, max_num_seqs=8)

    # 给每一个请求分配一个全局编号
    def _get_sid(self):
        sid = self._seq_counter
        self._seq_counter += 1
        return sid

    # 判断序列是否结束
    def _check_finish(self,seq):
        if seq.output_len >= seq.max_token:
            seq.finish("max_token")
        elif seq.output_ids[-1] in self.eos_ids:
            seq.finish("eos")

    @torch.no_grad()
    def step(self):
        """ 推进一步 """
        # admited是这一步刚进来的，需要做prefill的，running是正在处理的，admited是被包含在running里面的
        retired,running,admited = self.scheduler.schedule()

        # 处理当前这一步刚刚加入进来的，需要prefill的序列
        for seq in admited:
            ids = torch.tensor([seq.prompt_ids])
            lg = self.model.forward(ids,torch.arange(seq.prompt_len),self.cache,0,seq.seq_id)   # lg:[1,L,vocab]
            seq.append_token(lg[0,-1,:].argmax(-1).item())
            self._check_finish(seq)

        # 批量decode
        active = [s for s in running if not s.is_finished]
        if active:
            seq_ids = [seq.seq_id for seq in active]
            pos = self.cache.prepare_decode(seq_ids) # 给这一批的seq预留位置 pos的形状是[B]
            x = torch.tensor([[s.last_token] for s in active])  # [B,1]，B 条序列各一个 token
            lg = self.model.forward_batch_decode(x,pos,self.cache,seq_ids)
            for i,seq in enumerate(active):
                seq.append_token(lg[i,-1,:].argmax(-1).item())
                self._check_finish(seq)

        return admited, active, retired

    @torch.no_grad()
    def generate_batch(self,prompts,max_token_list,verbose=False):
        """ 将用户的prompts输入调度器，不断跑循环直到结束，最后再解码返回成文本 """
        if self.scheduler is None:
            raise ValueError("generate_batch 只支持 kv_backend='paged'")
        seqs = []
        """ 将用户输入转成词向量并加入调度器 """
        for prompt,max_token in zip(prompts,max_token_list):
            """ 
            prompt就是一段文本
            self.tok(prompt,return_tensors="pt") 结果是[1,L]
            self.tok(prompt,return_tensors="pt").input_ids [L]
            """
            ids = self.tok(prompt,return_tensors="pt").input_ids[0].tolist()
            s = Sequence(self._get_sid(),ids,max_token)
            self.scheduler.add(s)
            seqs.append(s)

        step = 0
        while self.scheduler.has_work:
            admited, active, retired = self.step()
            # 如果你想要看详细的日志
            if verbose:
                print(f"step {step:2d} admit={[s.seq_id for s in admited]} "
                      f"decode={[s.seq_id for s in active]} "
                      f"retire={[s.seq_id for s in retired]} "
                      f"used={self.cache.block_manager.num_used}")
            step += 1 
            if step >= 10000:
                raise RuntimeError("步数爆炸，检查调度器")

        return [self.tok.decode(s.output_ids,skip_special_tokens=True) for s in seqs]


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