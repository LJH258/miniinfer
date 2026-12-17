import torch
import torch.nn.functional as F

def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """
    x: [..., hidden]
    w: [hidden]
    注意：归一化在 float32 里做，再转回原 dtype —— 这是 bf16 下数值稳定的关键
    dtype = x.dtype
    x = x.float()
    var = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(var + eps)
    return (x * w.float()).to(dtype)
    上面的代码是原来的逻辑，存在两个问题：w.float() 每一次都要将权重矩阵类型转换一次
    第二个就是手工实现会被 PyTorch eager 拆成一长串独立算子
    解决办法就是采取融合算子
    """
    return F.rms_norm(x, (x.shape[-1],), w, eps)

def build_rope_tables(head_dim: int, theta: float, max_len: int, dtype, device):
    """预计算 RoPE 的 cos/sin 表，返回两张 [max_len, head_dim]

    为什么能预计算：角度只由「绝对位置」和「head_dim / theta」决定，
    跟层号无关、跟输入内容无关 —— 所以 28 层用的是同一张表。
    现在的代码是每层都重算一遍 inv_freq / cat / cos / sin，一步算 28 次，纯浪费。

    不同位置 p 的旋转弧度当然不一样；但“同一个位置 p 的 cos/sin 是多少”是确定的、跟哪一层、跟哪条请求、跟 q/k 的具体内容都无关。
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    ang = torch.arange(max_len, device=device).float()[:, None] * inv_freq[None, :]
    emb = torch.cat([ang, ang], dim=-1)          # [max_len, head_dim]
    cos = emb.cos().to(dtype).contiguous()
    sin = emb.sin().to(dtype).contiguous()
    return cos, sin

def apply_rope(q, k, positions, head_dim: int, theta: float,cos_tab=None,sin_tab=None):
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

    if cos_tab is not None:
        cos = cos_tab[positions][:,:,None,:]        
        sin = sin_tab[positions][:,:,None,:]     
    else:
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