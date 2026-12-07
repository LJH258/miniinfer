<<<<<<< HEAD
# 第一阶段：

首先需要说明第一阶段的任务：建立基础的Qwen3-0.6B的forward框架，就是什么优化都没有的

在真正写代码之前需要理清两个流程：

### 整体的大的数据流：

```
token ids        [1, 4]           ← 比如"你好，世"四个字，已经是数字了
   │ embed_tokens（查表）
   ▼
hidden           [1, 4, 1024]     ← 每个字变成 1024 个数
   │ × 28 层（下面详说）
   ▼
                 [1, 4, 1024]
   │ final RMSNorm
   ▼
                 [1, 4, 1024]
   │ lm_head（1024 → 151936）
   ▼
logits           [1, 4, 151936]   ← 每个位置上，对词表里每个字的打分
   │ 只取最后一个位置
   ▼
                 [1, 151936]  →  argmax  →  下一个字
```

### 再详细具体看一层里面到底做了什么：

```
x: [B, L, 1024]                        ← 这一层的输入
│
├─── 先存一份 ─────────────────────────────────┐
│                                              │
▼                                              │
RMSNorm(x)                                     │
│                                              │
▼                                              │
┌───────────── Attention ──────────────┐       │
│  q = W_q · h          [B, L, 2048]   │       │
│  k = W_k · h          [B, L, 1024]   │       │
│  v = W_v · h          [B, L, 1024]   │       │
│                                      │       │
│  拆头: q → [B,L,16,128]              │       │
│        k,v → [B,L, 8,128]            │       │
│                                      │       │
│  q = RMSNorm(q)  ← 按 128 维归一化    │       │
│  k = RMSNorm(k)  ← Qwen3 特有        │       │
│                                      │       │
│  q, k = RoPE(q, k)   ← 注入位置信息   │       │
│                                      │       │
│  k, v 复制成 16 个头的份（GQA）        │       │
│                                      │       │
│  attn = softmax(q·kᵀ/√128 + 因果mask)·v│      │
│  out  = W_o · attn    [B, L, 1024]   │       │
└──────────────────────────────────────┘       │
│                                              │
▼                                              │
x = x + out   ◄────────────────────────────────┘   ← 残差汇合
│
├─── 再存一份 ─────────────────────────────────┐
│                                              │
▼                                              │
RMSNorm(x)                                     │
│                                              │
▼                                              │
┌───────────── MLP (SwiGLU) ───────────┐       │
│  gate = W_gate · h    [B, L, 3072]   │       │
│  up   = W_up   · h    [B, L, 3072]   │       │
│  h    = silu(gate) * up              │       │
│  out  = W_down · h    [B, L, 1024]   │       │
└──────────────────────────────────────┘       │
│                                              │
▼                                              │
x = x + out   ◄────────────────────────────────┘   ← 残差汇合
│
▼
交给下一层
```

下面根据代码的主要函数来讲一下这个概念：

### RoPE：

attention 的核心运算是 `q · kᵀ`。把一句话打乱顺序，只是把分数矩阵的行列也打乱，**分数值本身不变**。比如你打我和我打你这两句话的 q、k 集合是一样的，attention 算出来的东西也就一样。这对于模型来说肯定不行

解决办法就是：把 q、k **旋转**一个和位置相关的角度

公式是：

```
x' = x·cosθ − y·sinθ
y' = y·cosθ + x·sinθ
```

这个具体做了什么事情先用大白话讲清楚：一个token的特征向量有head_dim（128）维度，两两配对，就是0和64，1和65配对，然后去旋转一个角度得出q_out和k_out

### Attention：

1. **算三个投影** —— 每个字用三把不同的尺子各量一遍，得到 q、k、v
2. **拆头** —— 2048 维的 q 其实是 16 个 128 维的 q 拼起来的，切开（k/v 切成 8 个）
3. **对 q、k 归一化** —— 每个头那 128 维先拉齐长度（Qwen3 特有，别的模型没有）
4. **加位置信息** —— 调用上一段写好的 `apply_rope`
5. **GQA 复制** —— q 有 16 个头，k/v 只有 8 个，各复制 2 份才能一一配对
6. **换轴** —— 把 head 维提到前面，方便按批做矩阵乘
7. **打分 + 屏蔽未来 + softmax + 加权求和** —— 核心那一步
8. **合头 + 输出投影** —— 16 个头拼回 2048 维，再压回 hidden

### MLP：

普通的FFN，是有两层的线性层：

```
x:      [B, L, 1024]
W1:     [4096, 1024]     ← 升维 4 倍 
x:		[B, L, 4096]
ReLU:   逐元素，负数变 0
W2:     [1024, 4096]     ← 降回 1024
x:      [B, L, 1024]
输出:    [B, L, 1024]
```

而现在的激活函数是：

SwiGLU：三个线性层 + 门控：

```
gate = W_gate · x          # [B, L, 3072]
up   = W_up   · x          # [B, L, 3072]
h    = silu(gate) * up     # 逐元素相乘
out  = W_down · h          # [B, L, 1024]
```

| 步骤 | 干什么                 | 类比                         |
| ---- | ---------------------- | ---------------------------- |
| 升维 | 1024 维 → 3072 维      | 把一个问题摊开成三条思路     |
| 门控 | 一路当闸门，一路当内容 | 决定哪条思路值得留           |
| 相乘 | 闸门 × 内容            | 只放行有用的部分             |
| 降维 | 3072 维 → 1024 维      | 把三条思路的结论汇总成一句话 |

真实实现里，`gate` 和 `up` 可以**拼成一个矩阵**一次算完：

```
W_gate: [3072, 1024]
W_up:   [3072, 1024]
拼起来: W_gate_up: [6144, 1024]     ← 上下拼

一次 matmul:
  h @ W_gate_up.T  →  [B, L, 6144]
  然后 split 成两半:
    gate = 前 3072
    up   = 后 3072
```

### 部署命令：

建立虚拟环境：

```
cd D:\DeskTop\miniinfer
py -3.13 -m venv .venv
```

激活：

```
.\.venv\Scripts\Activate.ps1
报错：
无法加载文件 ...\Activate.ps1，因为在此系统上禁止运行脚本
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

装依赖和下载模型：

```
python -m pip config --site set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install torch transformers safetensors modelscope

$env:MODELSCOPE_CACHE = "D:\DeskTop\miniinfer\.cache"
modelscope download --model Qwen/Qwen3-0.6B --local_dir .\models\Qwen3-0.6B
```

验证：

```
# 只跑第 1-2 级，不需要模型，3 秒
python verify.py

# 跑全部 6 级
python verify.py --model .\models\Qwen3-0.6B --max-tokens 8
```

跑真正的速率生成：

```
python miniinfer_first.py --model .\models\Qwen3-0.6B --prompt "你好，介绍一下你自己" --max-tokens 64
prompt 4 tok | 生成 32 tok | TTFT 210.7 ms | 总 8996.5 ms | 3.6 tok/s
```

# 第二阶段：

## 实现kvcache:

先来一句话总结：

KvCache的本质就是将历史算过的28层的KV存下来，decode阶段不再重复计算历史token的投影，RoPE，MLP，只算新token的这一份，然后拿新q去和cache里面的历史 K + 新 K做attention，如果没有就需要去重复计算前L-1个token1的qkv ，MLP输出，但是因果注意力下，他们看不到新加的token，所以它算得还是和之前得相同。

重点代码的实现在generate部分：

```
if use_cache:
        # 1：建缓存
        cache = KVCache(
            n_layers = cfg["num_hidden_layers"],
            max_len = max_len,
            n_kv_head = cfg["num_key_value_heads"],
            head_dim = cfg["head_dim"],
            dtype = dtype,
        )
        # 2: prefill阶段
        logits = forward(ids,sd,cfg,torch.arange(prompt_len),collect_layers=True,cache=cache,start=0)
        n_calls += 1
        ttft = time.time() - t0

        # 3: 拿到第一个新token
        cur = logits[:,-1,:].argmax(dim=-1,keepdim=True)    # logits[:,-1,:]拿到[1,151936] 再取最后一个维度里面最大的那个值 -> [1,1]
        out_ids = [cur.item()]

        # 4: decode 阶段，每步只算一个
        for _ in range(max_tokens - 1):
            if out_ids[-1] == eos_ids:
                break
            pos = cache.length
            logits = forward(cur,sd,cfg,torch.tensor[pos],collect_layers=True,cache=cache,start=pos)
            n_calls += 1
            cur = logits[:,-1,:].argmax(dim=-1,keepdim=True)
            out_ids.append(cur.item())

        kv_mb = cache.nbytes() / 1024 / 1024 # 记录一下kvcache的大小
    else:
        out_ids = []
        cur_ids = ids
        for _ in range(max_tokens):
            logits = forward(cur_ids,sd,cfg,torch.arange(cur_ids.shape[1]),collect_layers=True)
            n_calls += 1
            nxt = logit[:,-1,:].argmax(dim=-1,keepdim=True)
            cur_ids = torch.cat([cur_ids,nxt],dim=1)
            out_ids.append(nxt.item())
            if out_ids[-1] == eos_ids:
                break
        ttft = None
        kv_mb = 0.0
```

## 加速比的分析：

我跑了两种 prompt 长度：

| prompt  | 生成 | 无 cache              | 有 cache             | 加速      |
| ------- | ---- | --------------------- | -------------------- | --------- |
| 4 tok   | 32   | 10.57 s（3.03 tok/s） | 5.50 s（5.82 tok/s） | **1.92×** |
| 202 tok | 16   | 17.72 s（0.90 tok/s） | 3.98 s（4.02 tok/s） | **4.45×** |

首先我们需要知道每一次前向的耗时是由两个部分组成：类比于打车很好理解，打车会有一个起步价，无论你去多远，都是这个价钱，之后还有一个里程费，你去得远这个钱就多，对应到这个forward就是，只要你做一次前向，都会有一个开销调度，这里实测出来是163ms，之后根据你token的数量多少，还有一个里程费：token×8.5ms

如果是无cache情况：

```
总耗时 = 32 次打车 × 起步价  +  总里程 × 8.5

32 × 163 ms                          = 5216 ms
(4+5+6+...+35) = 32 × 19.5 = 624 个 token
624 × 8.5 ms                         = 5304 ms
                          ─────────────────────
                                   合计 10520 ms = 10.52 秒
```

如果是有cache：

```
32 × 163 ms                          = 5216 ms
32 × 8.5 ms                          =  272 ms
                          ─────────────────────
                                   合计 5488 ms = 5.49 秒
```

会发现，因为这个开销调度比较高，当token数量不多的时候，加速比就不会很明显，再看第二个prompt长度202个token，当token变多的时候，开销调度占总比重就小，加速比就高。

# 第三阶段：

第三阶段的事情主要是实现了Block_Manager 和 PagedCache

## BlockManager ：

这个主要做两件事情：

第一个就是物理池块：管理num_blocks个块，给seq分配回收序列扩容

第二个就是做序列到块表的映射

## PagedCache：

分页缓存和原来的kvcache实现区别就是：

KVCache    : [n_layers, max_len,     kv_head, head_dim]  一条请求一整段

PagedKVCache : [n_layers, num_blocks, bs, kv_head, head_dim]  按块存 + 页表

之前的请求，都是先默认分配这个max_len，分页的话就需要进行这个block的映射

整体代码编写的时候碰到了两个问题：

第一个就是关于PagedCache的write函数，这里会涉及到一个问题

原来的写法是：

```
# k_new : [1, L, n_kv_head, head_dim]
L = k_new.shape[1]    # 本次写入的 token 数
self.block_manager.append(seq_id,need)
blk,off = self._locate(seq_id,start,L)
self.k[layer_id,blk,off] = k_new[0]
self.v[layer_id,blk,off] = v_new[0]
```

这个会导致的问题就是：比如在prefill阶段，prompt有4个token，然后经过28层，这样就会申请出（28×4）/block_size这么多块，解决办法就是采用差值来判断是否需要扩容

```
need = (start + L) - self.block_manager.get_seq_len(seq_id)
if need > 0:
    self.block_manager.append(seq_id,need)
```

第二个问题就是关于这个cache.length长度推进问题：

在之前没有进行这个分页缓存的时候，cache.length的长度是在28轮前向做完之后再手动添加的，但是到了这个pagedkvcache的时候，就不能手动添加，首先第一个原来的无分页情况是针对单请求的，就是我们没有去写seq_id这个参数的，但是pagedkvcache这个是有分那一个seq_id的，而且是存在manager._len[seq_id]里。

解决办法就是实现了一个advance_to这样一样函数，就是在cache.py和pagedkvcache都实现这样的一个函数

在cache.py里面是这样的：

```
# 推进kvcache的长度
def advance_to(self,n):
    self.length = n
```

在pagedkvcache里面反而只是一个空函数，pagedkvcache真正的长度是有manager来管理的

但是为什么要都实现了，这个就涉及到一个涉及思想的思路了，`advance_to` 的角色：**接口抽象**，两个 cache 都实现 `advance_to`，目的是让 forward 不用关心具体 cache 类型

------

最后再说一下那个关于这个的性能问题，具体性能不好测，因为其实如果你是单请求，你甚至不分页还更快，唯一测得一个性能就是显存的利用率，这个是比之前高了很多，这个也很好理解，之前给任何一个请求都是分一个max_len，现在按照你需要多少块我给你分，那就会利率用高一点。
