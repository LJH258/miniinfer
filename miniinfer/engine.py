import time
import torch
from transformers import AutoTokenizer

from .model import Qwen3Model
from .cache import KVCache
from .sampler import Sampler
from .paged_cache import PagedCache
from .scheduler import Scheduler
from .sequence import Sequence
from .prefix_cache import PrefixCache

class Engine:
    """门面：外面只需要 Engine(model_dir).generate(prompt)"""

    def __init__(self, model_dir, max_len=2048, dtype=torch.float32, 
                 use_cache=True,kv_backend="contiguous",block_size=16,
                 prefix_cache=False,prefill_chunk=256,device="cpu",use_cuda_graph=False):
        self.device = torch.device(device)
        self.model = Qwen3Model(model_dir, dtype, device,rope_max_len=max_len)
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
        self._seq_counter = 1 # 0 号 seq 留给单请求路径（PagedCache.__init__ 里已经 alloc 了），批量从 1 开始
        self.num_preemptions = 0
        self.max_preempt_per_seq = 3 # 每一个seq最多被抢3次
        self.prefill_chunk = prefill_chunk
        self.graph_runner = None 
        if use_cache:
            if self.kv_backend == "contiguous":
                self.cache = KVCache(
                    n_layers=self.model.n_layers,
                    max_len=max_len,
                    n_kv_head=self.model.n_kv_head,
                    head_dim=self.model.head_dim,
                    dtype=dtype,
                    device=device,
                )
            elif self.kv_backend == "paged":
                self.cache = PagedCache(
                    n_layers=self.model.n_layers,
                    max_len=max_len,
                    n_kv_head=self.model.n_kv_head,
                    head_dim=self.model.head_dim,
                    dtype=dtype,
                    block_size=block_size,
                    device=device,
                )
                self.scheduler = Scheduler(self.cache.block_manager, max_num_seqs=8)
        if prefix_cache and self.cache is not None and kv_backend == "paged":
            self.cache.block_manager.prefix_cache = PrefixCache(block_size)
        # ★ 必须放在 self.cache 创建之后
        if use_cuda_graph and self.cache is not None and device != "cpu" and kv_backend == "paged":
            from .cuda_graph import DecodeGraphRunner
            self.graph_runner = DecodeGraphRunner(self.model, self.cache)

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

    # 抢占动作
    def _preempt(self,seq):
        """ 把一条序列踢出running队列：还块 -> 放回waiting队首 """
        self.cache.free(seq.seq_id)
        if seq in self.scheduler.running:
            self.scheduler.running.remove(seq)
        seq.status = "waiting"
        seq.preempted = True
        seq.preempt_count += 1
        self.scheduler.waiting.insert(0,seq)    # 插入队首
        self.num_preemptions += 1

    @torch.no_grad()
    def step(self):
        """ 推进一步 """
        # admited是这一步刚进来的，需要做prefill的，running是正在处理的，admited是被包含在running里面的
        retired,running,admited = self.scheduler.schedule()
        bm = self.cache.block_manager
        prefilling = [s for s in running if s.prefill_pos < s.prefill_end]
        # 处理当前这一步刚刚加入进来的，需要prefill的序列
        if prefilling:
            starts,lens,takes = [],[],[]    # 这条序列的起始位置，终点位置，这一段实际算几个
            for seq in prefilling:
                st = seq.prefill_pos
                take = min(seq.prefill_end - st,self.prefill_chunk)
                starts.append(st)
                lens.append(st + take)
                takes.append(take)
            Smax = max(takes)

            ids_buf,pos_buf = [],[]
            """ 
            ids_buf很好理解,因为每一个seq的prompt不一样长,需要拼接一下放进去
            [
            [10, 20, 30,  0],  # A 补了 1 个 0
            [40, 50,  0,  0],  # B 补了 2 个 0
            [60, 70, 80, 90]   # C 本来就是最长，不用补
            ]类似于这种
            pos_buf这个是作用于位置编码,原来我们的位置编码直接就是arange(seq_len)，但是现在每一个不一样长，所以也需要填充
            [
            [0, 1, 2, 0],  # A 的真实位置是 0,1,2,补位的地方位置随便填 0
            [0, 1, 0, 0],  # B 的真实位置是 0,1
            [0, 1, 2, 3]   # C 的真实位置是 0,1,2,3
            ]
            """
            for seq, en, st, take in zip(prefilling, lens, starts, takes):
                toks = (seq.prompt_ids + seq.output_ids)[:en]
                # 原来是全部补齐，toks + [0] * need_pad
                ids_buf.append(toks[st:en] + [0] * (Smax - take))
                pos_buf.append(list(range(st, en)) + [0] * (Smax - take))

            # 先推进 _lens
            for seq,take in zip(prefilling,takes):
                bm.append(seq.seq_id, take)

            ids_t = torch.tensor(ids_buf,device=self.device)
            pos_t = torch.tensor(pos_buf,device=self.device)
            seq_ids = [s.seq_id for s in prefilling]

            # lg 现在是后缀的 logits
            lg = self.model.forward_batch_prefill(ids_t,pos_t,lens,starts,self.cache,seq_ids)

            for i,(seq,st,en,take) in enumerate(zip(prefilling,starts,lens,takes)):
                seq.prefill_pos = en
                if seq.prefill_pos < seq.prefill_end:
                    continue                     # 还没算完，下一步继续
                # prefill 完成
                if not seq.output_len:           # 新请求：采第一个 token
                    seq.append_token(lg[i, take - 1, :].argmax(-1).item())
                    self._check_finish(seq)
                # 写满的块登记进前缀缓存
                if bm.prefix_cache is not None:
                    toks = (seq.prompt_ids + seq.output_ids)[:seq.prefill_end]
                    bm.prefix_cache.register(toks, bm.get_block_table(seq.seq_id))

        
        active = [s for s in running if (not s.is_finished) and (not s.is_prefilling)]
        # 预检：判断这一批的seq能decode1一个位置嘛
        # 在真正进入批量 decode 之前，先确认块池里的物理块够不够这一批序列各长 1 个 token，
        # 因为是批量的原因，如果说这一批的一部分可以decode生成，下一部分不行，那就很难回退了
        while active:
            if self.cache.can_grow([seq.seq_id for seq in active]):
                break
            victim = active[-1]
            if victim.preempt_count >= self.max_preempt_per_seq:
                victim.finish("kv_oom")
                active.pop()
                continue
            active.pop()
            self._preempt(victim)
            
        # 批量decode
        if active:
            seq_ids = [seq.seq_id for seq in active]
            if self.graph_runner is not None and len(active) <= 32:
                pos,blk,off = self.cache.compute_decode_positions(seq_ids)
                lens = [bm.get_seq_len(sid) for sid in seq_ids]
                tables = [bm.get_block_table(sid) for sid in seq_ids]
                x = [s.last_token for s in active]
                logits = self.graph_runner.run(x,pos,blk,off,tables,lens)
            else:
                pos = self.cache.prepare_decode(seq_ids) # 给这一批的seq预留位置 pos的形状是[B]
                x = torch.tensor([[s.last_token] for s in active],device=self.device)  # [B,1]，B 条序列各一个 token
                logits = self.model.forward_batch_decode(x,pos,self.cache,seq_ids)
            for i,seq in enumerate(active):
                seq.append_token(logits[i,-1,:].argmax(-1).item())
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
        ids = self.tok(prompt, return_tensors="pt").input_ids.to(self.device)
        prompt_len = ids.shape[1]
        if prompt_len + max_tokens > self.max_len:
            raise ValueError(f"prompt+max_tokens 超过 max_len({self.max_len})")

        t0 = time.time()
        out_ids = []

        if self.use_cache:
            # ---- prefill ----
            self.cache.reset()
            logits = self.model.forward(ids, torch.arange(prompt_len,device=self.device), self.cache, 0)
            ttft = time.time() - t0

            cur = self.sampler(logits[:, -1, :])
            out_ids.append(cur.item())

            # ---- decode ----
            for _ in range(max_tokens - 1):
                if out_ids[-1] in self.eos_ids:
                    break
                pos = self.cache.length                     # 绝对位置
                logits = self.model.forward(
                    cur, torch.tensor([pos],device=self.device), self.cache, pos
                )
                cur = self.sampler(logits[:, -1, :])
                out_ids.append(cur.item())
        else:
            # ---- 对照：每步全量重算 ----
            cur_ids = ids
            for _ in range(max_tokens):
                logits = self.model.forward(cur_ids, torch.arange(cur_ids.shape[1],device=self.device))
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
