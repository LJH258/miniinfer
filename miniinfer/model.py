import torch
import torch.nn.functional as F

from .loader import load_config, load_weights
from .ops import rms_norm, apply_rope, build_rope_tables

class Qwen3Attention:
    def __init__(self, cfg, sd, layer_id):
        p = f"model.layers.{layer_id}.self_attn."
        self.layer_id = layer_id
        self.n_q = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]
        self.head_dim = cfg["head_dim"]
        self.eps = cfg["rms_norm_eps"]
        self.theta = cfg["rope_theta"]

        self.q_proj = sd[p + "q_proj.weight"]
        self.k_proj = sd[p + "k_proj.weight"]
        self.v_proj = sd[p + "v_proj.weight"]
        self.o_proj = sd[p + "o_proj.weight"]
        self.q_norm = sd[p + "q_norm.weight"]
        self.k_norm = sd[p + "k_norm.weight"]
        self.rope_cos = None      # 由 Qwen3Model 统一建表后赋值，所有层共用
        self.rope_sin = None

    def forward(self, h, positions, cache=None, start=0,seq_id=0):
        B, L, _ = h.shape
        nq, nkv, hd = self.n_q, self.n_kv, self.head_dim

        q = (h @ self.q_proj.T).view(B, L, nq, hd)
        k = (h @ self.k_proj.T).view(B, L, nkv, hd)
        v = (h @ self.v_proj.T).view(B, L, nkv, hd)

        q = rms_norm(q, self.q_norm, self.eps)
        k = rms_norm(k, self.k_norm, self.eps)
        q, k = apply_rope(q, k, positions, hd, self.theta, self.rope_cos, self.rope_sin)

        if cache is not None:
            cache.write(self.layer_id, start, k, v,seq_id)
            k_all, v_all = cache.read(self.layer_id, start + L,seq_id)
        else:
            k_all, v_all = k, v

        rep = nq // nkv
        if rep > 1:
            k_all = k_all.repeat_interleave(rep, dim=2)
            v_all = v_all.repeat_interleave(rep, dim=2)

        q = q.transpose(1, 2)
        k_all = k_all.transpose(1, 2)
        v_all = v_all.transpose(1, 2)

        if cache is None:
            out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
        else:
            N = start + L
            mask = torch.ones(L, N, dtype=torch.bool, device=q.device).tril(diagonal=start)
            out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask)

        out = out.transpose(1, 2).reshape(B, L, nq * hd)
        return out @ self.o_proj.T

    def forward_batch_decode(self,h,positions,cache,seq_ids):
        # 批处理 decode：B 条序列同时走一次前向（每条 L=1）
        B,L,_ = h.shape
        assert L==1 ,"forward_batch_decode 只处理 decode（L=1）"
        nq, nkv, hd = self.n_q, self.n_kv, self.head_dim

        q = (h @ self.q_proj.T).view(B,L,nq,hd)
        k = (h @ self.k_proj.T).view(B,L,nkv,hd)
        v = (h @ self.v_proj.T).view(B,L,nkv,hd)

        q = rms_norm(q,self.q_norm,self.eps)
        k = rms_norm(k,self.k_norm,self.eps)
        q,k = apply_rope(q,k,positions[:,None],hd,self.theta,self.rope_cos,self.rope_sin)

        cache.write_batch(self.layer_id,seq_ids,positions,k,v)
        k_all,v_all,mask = cache.read_batch(self.layer_id,seq_ids)

        rep = nq // nkv
        if rep > 1:
            k_all = k_all.repeat_interleave(rep,dim=2)
            v_all = v_all.repeat_interleave(rep,dim=2)

        q = q.transpose(1, 2)                # [B, nq, 1, hd]
        k_all = k_all.transpose(1, 2)        # [B, nq, N, hd]
        v_all = v_all.transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask)
        out = out.transpose(1, 2).reshape(B, L, nq * hd)
        return out @ self.o_proj.T

    def forward_batch_prefill(self,h,positions,lens,starts,cache,seq_ids):
        """ 
        h:[B,L,n_kv,hd]
        positions:[B,L]
        len:list[int] 每条prompts_ids的绝对长度
        """
        B,L,_ = h.shape     # L = 待算后缀，不是全长
        nq, nkv, hd = self.n_q, self.n_kv, self.head_dim
        q = (h @ self.q_proj.T).view(B,L,nq,hd)
        k = (h @ self.k_proj.T).view(B,L,nkv,hd)
        v = (h @ self.v_proj.T).view(B,L,nkv,hd)

        q = rms_norm(q,self.q_norm,self.eps)
        k = rms_norm(k,self.k_norm,self.eps)
        q,k = apply_rope(q,k,positions,hd,self.theta,self.rope_cos,self.rope_sin)

        cache.write_batch_prefill(self.layer_id,seq_ids,starts,lens,k,v)
        k_all,v_all,mask_pad = cache.read_batch(self.layer_id,seq_ids)

        rep = nq // nkv
        if rep > 1:
            k_all = k_all.repeat_interleave(rep,dim=2)
            v_all = v_all.repeat_interleave(rep,dim=2)

        """ 
        掩码加工,对于prefill阶段来说,j<=i
        mask_pad:[B,1,1,N]
        假定有3个seq:
        seq 0: 10 > [0..9]  全 True   [T,T,T,T,T,T,T,T,T,T]
        seq 1:  2 > [0..9]  前 2 True [T,T,F,F,F,F,F,F,F,F]
        seq 2:  7 > [0..9]  前 7 True [T,T,T,T,T,T,T,F,F,F]
        但是这个是decode阶段,预测下一个token是要看到之前所有的token,但是prefill阶段第1个token只能看到第0个token
        所以来了一个下三角掩码 torch.tril,再与这个mask_pad掩码合并得出最后的掩码矩阵
        """
        """ 
        这个是带有前缀缓存的掩码矩阵
        假设：
        某条序列 seq0，命中 1 块前缀 = 16 个 token。
        后缀要 prefill 5 个 token。
        那么总长是 16 + 5 = 21
        q_pos（每个 query 的绝对位置） = [16, 17, 18, 19, 20]       形状 [S, 1] = [5, 1]
        k_pos（每个 key 的绝对位置）   = [0, 1, 2, ..., 20]         形状 [1, N] = [1, 21]
        然后这个causal是：
                            key 绝对位置 j: 0 1 2 ... 15 | 16 17 18 19 20
        query i=0 (pos=16):          T T T ... T  |  T  F  F  F  F
        query i=1 (pos=17):          T T T ... T  |  T  T  F  F  F
        query i=2 (pos=18):          T T T ... T  |  T  T  T  F  F
        query i=3 (pos=19):          T T T ... T  |  T  T  T  T  F
        query i=4 (pos=20):          T T T ... T  |  T  T  T  T  T
        """
        N = k_all.shape[1]
        st_t = torch.tensor(starts,dtype=torch.long,device=q.device).view(B,1,1)    # [B,1,1]   每条序列的起点
        q_pos = torch.arange(L,device=q.device).view(1,L,1) + st_t                  # [B,L,1]   
        k_pos = torch.arange(N,device=q.device).view(1,1,N)                         # [1,1,N]
        causal = k_pos <= q_pos                                     # [B,L,N]
        mask = causal[:,None,:,:] & mask_pad                        # [B,1,L,N]

        q = q.transpose(1, 2)                # [B, nq, 1, hd]
        k_all = k_all.transpose(1, 2)        # [B, nq, N, hd]
        v_all = v_all.transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask)
        out = out.transpose(1, 2).reshape(B, L, nq * hd)
        return out @ self.o_proj.T


class Qwen3MLP:
    def __init__(self, cfg, sd, layer_id):
        p = f"model.layers.{layer_id}.mlp."
        self.gate_proj = sd[p + "gate_proj.weight"]
        self.up_proj = sd[p + "up_proj.weight"]
        self.down_proj = sd[p + "down_proj.weight"]

    def forward(self, h):
        gate = F.silu(h @ self.gate_proj.T)
        up = h @ self.up_proj.T
        return (gate * up) @ self.down_proj.T


class Qwen3DecoderLayer:
    def __init__(self, cfg, sd, layer_id):
        p = f"model.layers.{layer_id}."
        self.eps = cfg["rms_norm_eps"]
        self.input_norm = sd[p + "input_layernorm.weight"]
        self.post_norm = sd[p + "post_attention_layernorm.weight"]
        self.self_attn = Qwen3Attention(cfg, sd, layer_id)
        self.mlp = Qwen3MLP(cfg, sd, layer_id)

    def forward(self, h, positions, cache=None, start=0,seq_id = 0):
        h = h + self.self_attn.forward(
            rms_norm(h, self.input_norm, self.eps), positions, cache, start,seq_id
        )
        h = h + self.mlp.forward(rms_norm(h, self.post_norm, self.eps))
        return h

    def forward_batch_decode(self, h, positions, cache, seq_ids):
        h = h + self.self_attn.forward_batch_decode(
            rms_norm(h, self.input_norm, self.eps), positions, cache, seq_ids
        )
        h = h + self.mlp.forward(rms_norm(h, self.post_norm, self.eps))
        return h

    def forward_batch_prefill(self,h,positions,lens,starts,cache,seq_ids):
        h = h + self.self_attn.forward_batch_prefill(
            rms_norm(h, self.input_norm, self.eps), positions,lens,starts, cache, seq_ids
        )
        h = h + self.mlp.forward(rms_norm(h, self.post_norm, self.eps))
        return h


class Qwen3Model:
    def __init__(self, model_dir, dtype=torch.float32, device="cpu",rope_max_len=2048):
        self.cfg = load_config(model_dir)
        self.device = torch.device(device)
        sd = load_weights(model_dir, dtype, device)
        cfg = self.cfg

        self.eps = cfg["rms_norm_eps"]
        self.embed = sd["model.embed_tokens.weight"]
        self.layers = [
            Qwen3DecoderLayer(cfg, sd, i) for i in range(cfg["num_hidden_layers"])
        ]
        self.norm = sd["model.norm.weight"]
        # RoPE 表只算一次，28 层共用（显存：max_len × head_dim × 2 × 2 字节，2048 时约 1 MB）
        self.rope_cos, self.rope_sin = build_rope_tables(
            cfg["head_dim"], cfg["rope_theta"], rope_max_len, dtype, self.device
        )
        for layer in self.layers:
            layer.self_attn.rope_cos = self.rope_cos
            layer.self_attn.rope_sin = self.rope_sin
        
        if cfg.get("tie_word_embeddings", False):
            self.lm_head = self.embed          # 复用词嵌入，不单独占内存
        else:
            self.lm_head = sd["lm_head.weight"]

    @property
    def n_layers(self):
        return len(self.layers)

    @property
    def n_kv_head(self):
        return self.cfg["num_key_value_heads"]

    @property
    def head_dim(self):
        return self.cfg["head_dim"]

    def forward(self, input_ids, positions, cache=None, start=0,seq_id=0):
        h = self.embed[input_ids]
        for layer in self.layers:
            h = layer.forward(h, positions, cache, start,seq_id)

        # 28 层都写完了，才推进游标
        if cache is not None:
            cache.advance_to(start + input_ids.shape[1])

        h = rms_norm(h, self.norm, self.eps)
        return h @ self.lm_head.T       # h: [B, L, hidden] → [B, L, vocab]

    def forward_batch_decode(self,input_ids,positions,cache,seq_ids):
        h = self.embed[input_ids]
        for layer in self.layers:
            h = layer.forward_batch_decode(h,positions,cache,seq_ids)

        h = rms_norm(h,self.norm,self.eps)
        return h @ self.lm_head.T

    def forward_batch_prefill(self,input_ids,positions,lens,starts,cache,seq_ids):
        h = self.embed[input_ids]
        for layer in self.layers:
            h = layer.forward_batch_prefill(h,positions,lens,starts,cache,seq_ids)

        h = rms_norm(h,self.norm,self.eps)
        return h @ self.lm_head.T

        