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
    def __init__(self,n_layers,max_len,n_kv_head,head_dim,dtype=torch.float32,block_size=16,default_seq=0):
        self.block_size = block_size
        self.default_seq = default_seq
        num_blocks = math.ceil(max_len/self.block_size)

        self.block_manager = BlockManager(num_blocks,block_size)
        self.block_manager.alloc_seq(default_seq)
        shape = (n_layers,num_blocks,block_size,n_kv_head,head_dim)
        self.k = torch.zeros(shape,dtype=dtype)
        self.v = torch.zeros(shape,dtype=dtype)

    # 逻辑位置 -> (块号，块内偏移)  判断当前seq中L个token占的块和偏移
    def _locate(self,seq_id,start,L):
        bs = self.block_size
        seq_tables = self.block_manager.get_block_table(seq_id)
        blk = torch.tensor([seq_tables[i // bs] for i in range(start,start + L)],dtype = torch.long)
        off = torch.tensor([i % bs for i in range(start,start + L)],dtype = torch.long)
        return blk,off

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
        self.k[layer_id,blk,off] = k_new[0]
        self.v[layer_id,blk,off] = v_new[0]

    # 将当前这个seq_id ，layer_id这一层从0到upto的kv都读出来
    def read(self,layer_id,upto,seq_id=None):
        seq_id = self.default_seq if seq_id is None else seq_id
        n_kv,head_dim = self.k.shape[-2],self.k.shape[-1]
        if upto == 0:
            z = torch.zeros(1,0,n_kv,head_dim,dtype=self.k.dtype)
            return z,z
        bs = self.block_size
        nb = math.ceil(upto / bs)
        seq_tables = self.block_manager.get_block_table(seq_id)[:nb]
        tables = torch.tensor(seq_tables,dtype=torch.long)
        """
        self.k[layer_id] 取某一层 -> [num_blocks,bs,n_kv,hd]
        self.k[layer_id][tables] -> [ns,bs,n_kv,hd] 就如果tables的值是753，那这个第0维的值就是753
        之后reshape之后是[nb*bs,n_kv,head_dim] 之后再把后面的尾块给切掉，只要0到upto
        最后返回的时候再加一个维度：[1,upto,n_kv,hd]
        """
        kk = self.k[layer_id][tables].reshape(nb*bs,n_kv,head_dim)[:upto]
        vv = self.v[layer_id][tables].reshape(nb*bs,n_kv,head_dim)[:upto]
        return kk[None],vv[None]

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