import torch

def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """
    x: [..., hidden]
    w: [hidden]
    注意：归一化在 float32 里做，再转回原 dtype —— 这是 bf16 下数值稳定的关键
    """
    dtype = x.dtype
    x = x.float()
    var = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(var + eps)
    return (x * w.float()).to(dtype)

def apply_rope(q, k, positions, head_dim: int, theta: float):
    """
    q: [B, L, n_q_head,  head_dim]
    k: [B, L, n_kv_head, head_dim]
    positions: [L]，当前这段 token 的【绝对位置】。无 cache 时就是 arange(L)。
    实现了batch 的功能，要将这个positions变成：[B,L],如果还是[L],那会导致8个batch共用一个position
    """
    positions = positions[None,:] if positions.dim() == 1 else positions 
    assert positions.shape[-1] == q.shape[1],"positions 长度必须等于 q 的序列长度"
    dtype = q.dtype
    device = q.device
    positions = positions.to(device)

    # 每个维度对应的角速度
    inv_freq = 1.0/(theta ** (torch.arange(0,head_dim,2,device=device).float()/head_dim))

    # 计算每个位置需要转多少弧度 位置×角速度
    freqs = positions.to(device).float()[...,None] * inv_freq[None,:] # [L,head_dim/2]

    # 复制一遍接在后面，拼成 head_dim 维
    emb = torch.cat([freqs,freqs],dim=-1) # [L,head_dim]

    # 计算cosθ和sinθ
    """
    因为这个emb只是角度
    而最后的公式是：x' = x·cosθ - y·sinθ
                   y' = y·cosθ + x·sinθ  
    """
    cos = emb.cos().to(dtype)[:,:,None,:]    # [1,L,1,head_dim]
    sin = emb.sin().to(dtype)[:,:,None,:]

    # 把后半搬到前面并且取负
    """
    q            = [x0, x1, ..., x63 | x64, x65, ..., x127]
    rotate_half  = [-x64, -x65, ..., -x127 | x0, x1, ..., x63]
                    └── 后半取负 ──┘        └── 前半原样 ──┘
    """
    def rotate_half(x):
        x1 = x[..., : head_dim // 2]
        x2 = x[..., head_dim // 2 :]
        return torch.cat([-x2, x1], dim=-1)

    # 最后计算这个qk
    q_out = q * cos + rotate_half(q) * sin
    k_out = k * cos + rotate_half(k) * sin
    return q_out,k_out