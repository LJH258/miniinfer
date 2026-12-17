"""
KVCache：按最大长度预分配的 KV 缓存。

故意用这个"坏"设计（一次性预分配 max_len），
因为阶段 3 的 PagedAttention 需要拿它当对照组：
"预分配在真实负载下浪费了多少显存"这个数字，必须有一个基线才能量。
"""

import torch


class KVCache:
    def __init__(self, n_layers, max_len, n_kv_head, head_dim, dtype=torch.float32,
                 device="cpu"):
        self.device = torch.device(device)
        # 形状 [层数, 最大长度, kv头数, 每头维度]
        # 注意是 kv_head(8) 不是 q_head(16)：GQA 的复制在读出来之后才做
        shape = (n_layers, max_len, n_kv_head, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=self.device)
        self.v = torch.zeros(shape, dtype=dtype, device=self.device)

        # 已经存了多少 token
        self.length = 0

    def write(self, layer_id, start, k_new, v_new, seq_id=None):
        """k_new / v_new: [B, L, n_kv_head, head_dim]，当前只支持 B=1"""
        L = k_new.shape[1]                      # 本次写入的 token 数
        self.k[layer_id, start:start + L] = k_new[0]
        self.v[layer_id, start:start + L] = v_new[0]

    def read(self, layer_id, upto, seq_id=None):
        """取出 [0, upto) 并补回 batch 维 -> [1, upto, n_kv_head, head_dim]"""
        return (self.k[layer_id, :upto][None],
                self.v[layer_id, :upto][None])

    def nbytes(self):
        """占用多少字节（k 和 v 两块）"""
        return self.k.numel() * self.k.element_size() * 2

    def reset(self):
        # 不需要清零 k/v：读的范围由 upto 决定，旧数据永远不会被读到
        self.length = 0

    # 推进kvcache的长度
    def advance_to(self,n):
        self.length = n
