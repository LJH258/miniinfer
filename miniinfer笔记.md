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

=======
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

>>>>>>> b7e150f8daf4508dcbedd1c0d467f0bae7ff2c88
