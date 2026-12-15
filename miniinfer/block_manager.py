import math
import torch
"""
BlockManager 
这个主要做两件事情：
第一个就是物理池块：管理num_blocks个块
第二个就是做序列到块表的映射
"""

class BlockManager:
    def __init__(self,num_blocks:int, block_size:int):
        self.num_blocks = num_blocks    # 有多少个块
        self.block_size = block_size    # 块大小

        self._free = list(range(num_blocks))    # 空闲块号链表
        self._used = set()                      # 已借出块号
        self._tables = {}                       # seq_id -> [block_id ...] 序列对应的块号
        self._lens = {}                         # seq_id 存了多少个token
        self._ref = {}                             # block_id -> 引用次数
        self.prefix_cache = None

    # 分配缓存块
    def _allocate(self,n:int) -> list:
        if n <= 0:
            return []
        if n > self.num_available():
            raise RuntimeError(f"块不够：还要 {n} 个，只剩 {self.num_available()} 个")
        out = []
        for _ in range(n):
            if self._free:
                bid = self._free.pop()
            else:
                # 空闲块如果用完了，就从这个前缀缓存块中取
                if self.prefix_cache is None:
                    raise RuntimeError(f"块不够：还要 {n} 个，且没有前缀缓存可逐出")
                bid = self.prefix_cache.evict_one(protected=self._used)
                if bid is None:
                    raise RuntimeError(f"块不够：还要 {n} 个，前缀缓存里也没得逐出")
            out.append(bid)
            self._ref[bid] = 1
            self._used.add(bid)
        return out

    # 回收缓存块
    def _release(self,block_ids):
        for b in block_ids:
            self._ref[b] = self._ref.get(b,1) -1 
            if self._ref[b] > 0:        # 说明还有其它块在引用，不能删
                continue
            self._used.discard(b)
            self._ref.pop(b,None)
            # 写满且在前缀缓存里面写过的块，就不放到free
            if not (self.prefix_cache and self.prefix_cache.has(b)):
                self._free.append(b)

    # 初始化新序列
    def alloc_seq(self,seq_id:int):
        # 登记一个新序列
        if seq_id in self._tables:
            raise ValueError(f"seq {seq_id} 已经存在了")
        self._tables[seq_id] = []
        self._lens[seq_id] = 0

    # 将算好内容的块挂载到一个seq上
    def attach(self,seq_id,bid):
        if seq_id not in self._tables:
            raise KeyError(f"seq {seq_id} 还没 alloc_seq")
        self._tables[seq_id].append(bid)          # ★ 顺序：按逻辑块号依次 append
        self._ref[bid] = self._ref.get(bid,0) + 1
        self._used.add(bid)
        if bid in self._free:
            self._free.remove(bid)

    # 计算n个token需要多少块
    def _blocks_needed(self,n_token:int) -> int:
        return math.ceil(n_token / self.block_size)

    # 公开版本：paged_cache.can_grow 要用
    def blocks_needed(self,n_token:int) -> int:
        return self._blocks_needed(n_token)

    # 真正可用的块数：free长度 + 登记到前缀缓存中的且已经没有块引用的块
    def num_available(self) -> int:
        n = len(self._free)
        if self.prefix_cache:
            n += sum(1 for b in self.prefix_cache.inv if self._ref.get(b,0)==0)
        return n

    # 判断是否可以分配（只查不改）
    def can_allocate(self,n_tokens:int,seq_id:int | None = None) -> bool:
        """
        n_tokens 是【增量】：
            can_allocate(100)          -> 一条新请求要 100 个 token，装得下吗
            can_allocate(1, seq_id=3)  -> 3 号请求再要 1 个 token，装得下吗
        """
        cur_len = self._lens.get(seq_id,0) if seq_id is not None else 0
        cur_blk = len(self._tables.get(seq_id,[])) if seq_id is not None else 0
        need = self._blocks_needed(cur_len + n_tokens) - cur_blk
        """
        关于这里为什么要使用cur_len + n_tokens 进去，而不直接用n_tokens 进去算
        设想一个场景 block_size = 4 当前序列用了2.5块 即cur_len = 10 ,我现在还需要2token，如果直接用n_tokens进去算，就会算出还需要多一个块
        但是事实上，不需要分配新块
        """
        return need <= self.num_available()

    # 序列扩容
    def append(self,seq_id:int ,n_tokens:int) -> list:
        """
        两个关键性质：
            原子性 —— 块不够就抛错，_tables 和 _lens 一个字都不改
            惰性   —— decode 时尾块没满就不分配，所以大多数步返回 []。
        """
        if seq_id not in self._tables:
            raise KeyError(f"seq {seq_id} 还没 alloc_seq")
        if n_tokens <= 0:
            return []
        old_len = self._lens[seq_id]    
        old_blk = self._tables[seq_id]  
        new_len = old_len + n_tokens    
        need = self._blocks_needed(new_len) - len(old_blk)

        new_ids = self._allocate(need)  # 这一步错了就直接报错返回，不会修改tables和lens的值
        self._tables[seq_id].extend(new_ids)
        self._lens[seq_id] = new_len
        return new_ids

    # 预留容量（不改已写入长度）
    def reserve(self,seq_id:int ,n_tokens:int) -> list:
        """
        为 seq 预留 n_tokens 的块容量，但【不改变】_lens。

        和 append 的区别：
            append(n)  表示的"这 n 个 token 已经写进去了"，会推进 _lens
            reserve(n) 只是"先把块占住，防止跑到一半块不够"

        为什么需要它：准入时如果只按 prompt 预留，多个请求同时长大会在中途把
        块池吃干，那时 append 抛错 —— 而写路径在中途，没法优雅回退。
        """
        if seq_id not in self._tables:
            raise KeyError(f"seq {seq_id} 还没 alloc_seq")
        need = self._blocks_needed(n_tokens) - len(self._tables[seq_id])
        if need <= 0:
            return []
        new_ids = self._allocate(need)      # 可能抛错，此时状态未变
        self._tables[seq_id].extend(new_ids)
        return new_ids

    # 序列回收
    def free_seq(self,seq_id:int) -> None:
        if seq_id not in self._tables:
            return 
        self._release(self._tables.pop(seq_id))
        self._lens.pop(seq_id)

    # 单个查询
    def get_block_table(self,seq_id:int) -> list:
        return self._tables[seq_id]
    def get_seq_len(self,seq_id:int) -> int:
        return self._lens[seq_id]
    # 这个序列占用了几个逻辑块
    def num_logical_blocks(self,seq_id:int) -> int:
        return len(self._tables[seq_id])
    # 逻辑块号到物理块号的映射
    # pos ：逻辑块号
    def locate(self,seq_id:int, pos:int):
        """
        这就是分页的全部秘密：
            块号 = block_table[pos // block_size]
            偏移 = pos % block_size
        """
        if pos < 0 or pos >= self._lens[seq_id]:
            raise IndexError(f"pos={pos} 超出 seq {seq_id} 的长度 {self._lens[seq_id]}")
        table = self._tables[seq_id]
        block_number = table[pos // self.block_size]
        offset = pos % self.block_size
        return block_number,offset

    # 查询（批量） 为后面的continues batching准备
    def batch_tables(self,seq_ids) -> torch.Tensor:
        """
        返回值是一个[len(seq_ids)，max_blocks]这样的张量
        短的序列在右边用0来补齐
        假如我现在要去查序列012所对应的块，这三个序列对应的tables分别是{0: [7, 3, 5], 1: [2], 2: [9, 4]}
        最后我们要返回的就是
        [[7, 3, 5],
        [2, 0, 0],
        [9, 4, 0]]  这样一个张量
        """
        max_blk = max((self.num_logical_blocks(seq_id) for seq_id in seq_ids),default=0)
        max_blk = max(max_blk,1)
        out = torch.zeros(len(seq_ids),max_blk,dtype=torch.long)
        for i,s in enumerate(seq_ids):
            t = self._tables[s]
            out[i,:len(t)] = torch.tensor(t,dtype=torch.long)
        return out
    # 返回每条序列的长度
    def batch_lens(self,seq_ids) -> torch.Tensor:
        return torch.tensor([self._lens[s] for s in seq_ids],dtype = torch.long)


    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_used(self) -> int:
        return len(self._used)

    @property
    def num_seqs(self) -> int:
        return len(self._tables)

    def utilization(self) -> float:
        """token 级利用率：真正存了 token 的位置 / 已借出的块容量"""
        tokens = sum(self._lens.values())
        cap = self.num_used * self.block_size
        return tokens / cap if cap else 0.0

    def __repr__(self):
        return (f"BlockManager(blocks={self.num_blocks}, size={self.block_size}, "
                f"free={self.num_free}, used={self.num_used}, seqs={self.num_seqs})")
