import math
import torch
from .block_manager import BlockManager

"""
PagedCache实现
分页缓存和原来的kvcache实现区别就是：
KVCache      : [n_layers, max_len,        kv_head, head_dim]   一条请求一整段
PagedKVCache : [n_layers, num_blocks, bs, kv_head, head_dim]   按块存 + 页表
之前的请求，都是先默认分配这个max_len，分页的话就需要进行这个block的映射
"""
class PagedCache:
    def __init__(self,n_layers,max_len,n_kv_head,head_dim,dtype=torch.float32,block_size=16,default_seq=0,device="cpu"):
        self.block_size = block_size
        self.default_seq = default_seq
        self.device = torch.device(device)
        num_blocks = math.ceil(max_len/self.block_size)

        self.block_manager = BlockManager(num_blocks,block_size)
        self.block_manager.alloc_seq(default_seq)
        # 多留一块 scratch 块（索引 num_blocks），只给 CUDA Graph 的 padding 行写 KV 用。
        # 不能让 padding 行写 block 0 —— 那可能正好属于某条真实序列（块是从池尾分配的）。
        self.scratch_block = num_blocks
        shape = (n_layers,num_blocks+1,block_size,n_kv_head,head_dim)
        self.k = torch.zeros(shape,dtype=dtype,device=self.device)
        self.v = torch.zeros(shape,dtype=dtype,device=self.device)
        # prepare_decode 里算好的「这一步要写的物理位置」，28 层复用
        self._dec_blk = None
        self._dec_off = None
        # 静态模式（CUDA Graph capture 时用）: (tables, lens, N)；正常模式为 None
        self._graph_static = None

    def _t(self,data,dtype=torch.long):
        """把 python 里的索引数据变成和 KV 同设备的张量

        所有「拿去索引或参与运算」的张量都必须走这里，否则 GPU 上会 device mismatch
        """
        return torch.tensor(data,dtype=dtype,device=self.device)

    # 逻辑位置 -> (块号，块内偏移)  判断当前seq中L个token占的块和偏移
    def _locate(self,seq_id,start,L):
        bs = self.block_size
        seq_tables = self.block_manager.get_block_table(seq_id)
        blk = self._t([seq_tables[i // bs] for i in range(start,start + L)])
        off = self._t([i % bs for i in range(start,start + L)])
        return blk,off
    
    # ========================================================
    # 单条接口：只处理一个seq
    # ========================================================
    # 写入
    def write(self,layer_id,start,k_new,v_new,seq_id=None):
        seq_id = self.default_seq if seq_id is None else seq_id 
        # k_new : [1, L, n_kv_head, head_dim]
        L = k_new.shape[1]    # 本次写入的 token 数
        # 利用算差值来判断是否需要扩容
        need = (start + L) - self.block_manager.get_seq_len(seq_id)
        if need > 0:
            self.block_manager.append(seq_id,need)
        blk,off = self._locate(seq_id,start,L)
        self.k[layer_id,blk,off] = k_new[0]     # k_new[0]的形状是[L, n_kv_head, head_dim]
        self.v[layer_id,blk,off] = v_new[0]

    # 将当前这个seq_id ，layer_id这一层从0到upto的kv都读出来
    def read(self,layer_id,upto,seq_id=None):
        seq_id = self.default_seq if seq_id is None else seq_id
        n_kv,head_dim = self.k.shape[-2],self.k.shape[-1]
        if upto == 0:
            z = torch.zeros(1,0,n_kv,head_dim,dtype=self.k.dtype,device=self.device)
            return z,z
        bs = self.block_size
        nb = math.ceil(upto / bs)
        seq_tables = self.block_manager.get_block_table(seq_id)[:nb]
        tables = self._t(seq_tables)
        """
        self.k[layer_id] 取某一层 -> [num_blocks,bs,n_kv,hd]
        self.k[layer_id][tables] -> [ns,bs,n_kv,hd] 就如果tables的值是753，那这个第0维的值就是753
        之后reshape之后是[nb*bs,n_kv,head_dim] 之后再把后面的尾块给切掉，只要0到upto
        最后返回的时候再加一个维度：[1,upto,n_kv,hd]
        """
        kk = self.k[layer_id][tables].reshape(nb*bs,n_kv,head_dim)[:upto]
        vv = self.v[layer_id][tables].reshape(nb*bs,n_kv,head_dim)[:upto]
        return kk[None],vv[None]

    # ========================================================
    # 批量接口：B 条序列同时 decode
    # ========================================================

    # 给每一个seq都先预留一个位置 返回[B]
    def prepare_decode(self,seq_ids):
        
        pos,blk,off = [],[],[]
        for seq in seq_ids:
            seq_len = self.block_manager.get_seq_len(seq)
            self.block_manager.append(seq,1)        # 让block_manager来判断是否需要分配新块
            b,o = self.block_manager.locate(seq,seq_len)
            pos.append(seq_len)
            blk.append(b)
            off.append(o)
        # 这一步要写的物理位置只算一次，28 层复用。
        # 否则 write_batch 每层都要 positions.tolist()，一步就是 28 次 GPU→CPU 同步
        self._dec_blk = self._t(blk)
        self._dec_off = self._t(off)
        return self._t(pos)

    # 纯 Python 版：只算 pos/blk/off，不建 GPU 张量（CUDA Graph 路径用，图内不能有 H2D 拷贝）
    def compute_decode_positions(self,seq_ids):
        pos,blk,off = [],[],[]
        for seq in seq_ids:
            seq_len = self.block_manager.get_seq_len(seq)
            self.block_manager.append(seq,1)
            b,o = self.block_manager.locate(seq,seq_len)
            pos.append(seq_len)
            blk.append(b)
            off.append(o)
        return pos,blk,off

    # 批量写入
    def write_batch(self,layer_id,seq_ids,positions,k_new,v_new):
        # k/v_new : [B,1,n_kv_head,head_dim] positions ：[B] 每个seq当前新token要写入的位置
        # 物理位置在 prepare_decode 里已经算好（每步一次），这里直接复用
        blk,off = self._dec_blk,self._dec_off
        """
        关于这里的self.k[layer_id,blk,off]涉及到pytorch的高级索引
        首先self.k的形状是shape = (n_layers,num_blocks,block_size,n_kv_head,head_dim)
        layer_id是一个标量，先把第0维消掉，之后blk和off是一个tensor，大小是len(blk)
        所以最后这个self.k[layer_id,blk,off]是一个[len(blk),n_kv_head,head_dim]这样的一个结果，并且blk[0]和off[0]是一一对应的
        """
        self.k[layer_id,blk,off] = k_new[:,0]       # k_new[:,0]的形状是[B, n_kv_head, head_dim]
        self.v[layer_id,blk,off] = v_new[:,0]

    # 批量读出 
    def read_batch(self,layer_id,seq_ids):
        # 静态模式（CUDA Graph capture 中）：用预分配好的 tables/lens/N，不建任何 tensor
        if self._graph_static is not None:
            tables,lens,N = self._graph_static
            return self.read_batch_static(layer_id,tables,lens,N)
        """
        这个函数的返回值是(k,v,mask)
        kv的形状是[B,N,n_kv_head,head_dim] 其中N是这一批序列中的max_len
        mask [B,1,1,N]
        上面那个针对单条seq读出有一个upto这个变量，这个更多指得是从0到upto的kv
        但是因为这里的seq的条数变多，采取的办法就是[B,N,n_kv_head,head_dim]这样的张量
        """
        # 先找seq_ids里面的最大值
        n_kv,hd = self.k.shape[-2],self.k.shape[-1]
        bs = self.block_size
        lens = [self.block_manager.get_seq_len(seq) for seq in seq_ids]
        N = max(lens)
        nb_max = math.ceil(N / bs)

        # 每一条的页表补齐到nb_max列
        tables = torch.zeros(len(seq_ids),nb_max,dtype=torch.long,device=self.device)
        for i,s in enumerate(seq_ids):
            # 注意取前 nb_max 个：准入时按最坏情况预留了块，块表可能比"实际写入所需"更长
            t = self.block_manager.get_block_table(s)[:nb_max]
            tables[i,:len(t)] = self._t(t)

        # [B,nb_max,n_kv_head,head_dim] -> [B,nb_max * bs,n_kv_head,head_dim] -> [B,N,n_kvhead,head_dim]
        kk = self.k[layer_id][tables].reshape(len(seq_ids),nb_max*bs,n_kv,hd)[:,:N]
        vv = self.v[layer_id][tables].reshape(len(seq_ids),nb_max*bs,n_kv,hd)[:,:N]

        # 计算掩码
        lens_t = self._t(lens)
        """
        假设N是10
        torch.arange(N) = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        [None,:]之后变成：[[0,1,2,3,4,5,6,7,8,9]]              # [1, 10]
        lens_t[:, None]           = [[10],                                # [3, 1]
                                    [ 2],
                                    [ 7]]
        广播比较 [1,10] < [3,1] → [3,10]
        就会得到：
        seq 0: 10 > [0..9]  全 True   [T,T,T,T,T,T,T,T,T,T]
        seq 1:  2 > [0..9]  前 2 True [T,T,F,F,F,F,F,F,F,F]
        seq 2:  7 > [0..9]  前 7 True [T,T,T,T,T,T,T,F,F,F]
        之后再[:,None,None,:]就得到[3,1,1,10]
        """
        mask = (torch.arange(N,device=self.device)[None,:] < lens_t[:,None])[:,None,None,:]
        return kk,vv,mask

    # 静态处理
    def read_batch_static(self,layer_id,tables,lens,N):
        n_kv,hd = self.k.shape[-2],self.k.shape[-1]
        bs = self.block_size
        B,nb = tables.shape
        kk = self.k[layer_id][tables].reshape(B,nb*bs,n_kv,hd)[:,:N]
        vv = self.v[layer_id][tables].reshape(B,nb*bs,n_kv,hd)[:,:N]
        mask = (torch.arange(N, device=self.device)[None,:] < lens[:,None])[:,None,None,:]
        return kk, vv, mask

    # 批量prefill写入
    def write_batch_prefill(self,layer_id,seq_ids,starts,lens,k_new,v_new):
        """ 
        lens [B,prompt_len] 每一个seq的prompt长度是多少
        k_new/v_new: [B,L_max,n_kv,head_dim]
        """
        bs = self.block_size
        n_kv,hd = k_new.shape[-2],k_new.shape[-1]
        for i,seq in enumerate(seq_ids):
            st,L = starts[i],lens[i]
            n_new = L - st
            nb = math.ceil(L/bs)
            """ 
            原来这里是t = torch.tensor(self.block_manager.get_block_table(seq),dtype=torch.long)
            原因是引入的chunked prefill之后,在scheduler的admit函数准入这个seq的时候,就会预先把这个seq所需要的所有的prompt的块都预留好
            但是你每一次可能就forward个chunked_len的长度的token，所以这里需要进行一个切片
            """
            t = self._t(self.block_manager.get_block_table(seq)[:nb])

            kk = self.k[layer_id][t].reshape(nb * bs,n_kv,hd)
            vv = self.v[layer_id][t].reshape(nb * bs,n_kv,hd)
            kk[st:L] = k_new[i,:n_new]      # 将k_new从0到n_new写到kkst之后
            vv[st:L] = v_new[i,:n_new]
            self.k[layer_id][t] = kk.reshape(nb, bs, n_kv, hd)    # 写回
            self.v[layer_id][t] = vv.reshape(nb, bs, n_kv, hd)

    """这一批序列各自再要 n 个位置，块【加起来】够不够"""
    def can_grow(self, seq_ids, n=1): 
        mgr = self.block_manager
        need = 0
        for sid in seq_ids:
            need += mgr.blocks_needed(mgr.get_seq_len(sid) + n) \
                    - mgr.num_logical_blocks(sid)
        return need <= mgr.num_free

    # ---------- 生命周期 ----------
    def reset(self):
        self.block_manager.free_seq(self.default_seq)
        self.block_manager.alloc_seq(self.default_seq)

    def free(self, seq_id):
        self.block_manager.free_seq(seq_id)

    @property
    def length(self):
        return self.block_manager.get_seq_len(self.default_seq)

    def nbytes(self):
        return self.k.numel() * self.k.element_size() * 2

    def utilization(self):
        return self.block_manager.utilization()

    def advance_to(self, n):
        # 这个由blockmanager自动维护
        pass
