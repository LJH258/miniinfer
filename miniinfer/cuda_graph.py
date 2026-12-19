import math
import torch

B_BUCKETS = (1, 2, 4, 8, 16, 32)
N_BUCKETS = (16, 32, 64, 128, 256, 512, 1024, 2048)


def _pick(value, buckets):
    for b in buckets:
        if b >= value:
            return b
    return None          # 超出最大桶 → 走 eager


class DecodeGraphRunner:
    def __init__(self, model, cache):
        self.model = model
        self.cache = cache
        self.graphs = {}          # (B_bucket, N_bucket) -> entry

    def run(self, x, pos, blk, off, tables, lens):
        """x: [B] int 当前批的序列的last token
        pos 当前批的绝对位置
        blk/off 本步写 KV 用的物理块号、块内偏移
        lens: list 每条序列的当前长度
        tables: list[list[int]] 每条序列的块表
        """
        B, N = len(pos), max(lens)
        Bb, Nb = _pick(B, B_BUCKETS), _pick(N, N_BUCKETS)
        entry = self.graphs.get((Bb, Nb))
        # 查图池 没有就捕获
        if entry is None:
            entry = self._capture(Bb, Nb)
            self.graphs[(Bb, Nb)] = entry

        dev = self.cache.device
        scratch = self.cache.scratch_block
        # 1) 填静态 buffer（在图外，合法）
        entry["x"][:B, 0] = torch.tensor(x, dtype=torch.long, device=dev)      # 注意：x 是拼接后的 list
        entry["x"][B:] = 0
        entry["pos"][:B] = torch.tensor(pos, dtype=torch.long, device=dev)
        entry["pos"][B:] = 0
        entry["blk"][:B] = torch.tensor(blk, dtype=torch.long, device=dev)
        entry["blk"][B:] = scratch          # padding 行写到 scratch 块，别踩真实序列的块
        entry["off"][:B] = torch.tensor(off, dtype=torch.long, device=dev)
        entry["off"][B:] = 0
        entry["lens"][:B] = torch.tensor(lens, dtype=torch.long, device=dev)
        entry["lens"][B:] = 1                       # ★ 别填 0，会 NaN
        entry["tables"].fill_(scratch)              # padding 行从 scratch 读，读到的结果是垃圾但会被丢弃
        for i, t in enumerate(tables):
            entry["tables"][i, :len(t)] = torch.tensor(t, dtype=torch.long, device=dev)

        # 2) replay GPU 按录好的图重新算一遍
        entry["graph"].replay()
        return entry["logits"][:B]

    def _capture(self, B, N):
        dev = self.cache.device
        # 分配静态 buffer
        nb = math.ceil(N / self.cache.block_size)
        scratch = self.cache.scratch_block
        entry = {
            "x":      torch.zeros(B, 1, dtype=torch.long, device=dev),
            "pos":    torch.zeros(B, dtype=torch.long, device=dev),
            "blk":    torch.full((B,), scratch, dtype=torch.long, device=dev),
            "off":    torch.zeros(B, dtype=torch.long, device=dev),
            "tables": torch.full((B, nb), scratch, dtype=torch.long, device=dev),
            "lens":   torch.ones(B, dtype=torch.long, device=dev),
        }
        # write_batch / read_batch 用的静态引用
        # 将静态 buffer 挂到 cache 上
        self.cache._dec_blk = entry["blk"]
        self.cache._dec_off = entry["off"]
        self.cache._graph_static = (entry["tables"], entry["lens"], N)

        seq_ids = list(range(B))          # 静态路径里其实不用，只为满足签名


        def run_once():
            return self.model.forward_batch_decode(
                entry["x"], entry["pos"], self.cache, seq_ids)

        # 先预热三次
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                run_once()
        torch.cuda.current_stream().wait_stream(s)

        # 正式捕获
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            entry["logits"] = run_once()

        entry["graph"] = g
        self.cache._graph_static = None       # ★ 用完置回 None，别影响 eager
        return entry