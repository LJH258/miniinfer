class Sampler:
    """现在只有贪心。阶段 4 加 temperature / top-k / top-p 时只改这里。"""

    def __init__(self, temperature=0.0):
        self.temperature = temperature

    def __call__(self, logits):
        """logits: [B, vocab] -> [B, 1]"""
        return logits.argmax(dim=-1, keepdim=True)