import torch
""" 调度器的实现 """
class Scheduler:
    def __init__(self,block_manager,max_num_seqs=8,max_prefill_token=4096):
        self.block_manager = block_manager
        self.max_num_seqs = max_num_seqs
        self.running = []
        self.waiting = []
        self.max_prefill_token = max_prefill_token

    def add(self,seq_id):
        self.waiting.append(seq_id)

    def _retire_finished(self):
        retired = [s for s in self.running if s.is_finished]
        if retired:
            # 必须先把它们从 running 里摘出去，否则下一步还会拿它们去 decode
            self.running = [s for s in self.running if not s.is_finished]
            for seq in retired:
                self.block_manager.free_seq(seq.seq_id)
        return retired

    def admit(self):
        admited = []
        # list(...) 复制一份再遍历：下面会 remove，直接遍历原列表会漏掉元素
        for seq in list(self.waiting):
            # running 里已经包含本轮刚准入的（下面会 append），所以只看它
            if len(self.running) >= self.max_num_seqs:
                break
            # 真正要 prefill 多长：
            #   新请求          -> prompt_len
            #   被抢占后恢复的  -> prompt + 已生成 - 1（= n_computed），比 prompt 长
            # 按 prompt_len 检查的话，恢复时 prefill 会中途块不够
            prefill_len = seq.n_computed if seq.output_len else seq.prompt_len
            tokens = (seq.prompt_ids + seq.output_ids)[:prefill_len]
            # 前缀缓存
            if self.block_manager.prefix_cache:
                hits,prefix_tokens = self.block_manager.prefix_cache.match(tokens)
                # 如果整条 prompt 恰好被整块命中，就没有 token 可算、拿不到 logits。
                # 所以至少留最后一个块重算（vLLM 也是这么处理的）。
                if prefix_tokens >= prefill_len and hits:
                    hits.pop()
                    prefix_tokens -= self.block_manager.block_size
            else:
                hits,prefix_tokens = [],0
            # 需要的块数 - 复用的块数才是真正需要分配的块数
            need_new = self.block_manager._blocks_needed(prefill_len) - len(hits)
            if need_new > self.block_manager.num_available():
                break
            self.waiting.remove(seq)
            self.block_manager.alloc_seq(seq.seq_id)
            # 将你算出有前缀缓存的块挂载到seq上
            for bid in hits:
                self.block_manager.attach(seq.seq_id,bid)
            """ 
            这里可以传全长的原因是attach并没有改seq的_len这个属性，只修改了_block这个属性
            """
            # 前缀缓存已经命中的部分已经算好了（已经写到kvcache里面了），就直接扩容就行
            self.block_manager.append(seq.seq_id,prefix_tokens)
            # 没命中的就先预留好空间
            self.block_manager.reserve(seq.seq_id,prefill_len)
            seq.start_pos = prefix_tokens
            seq.prefill_pos = prefix_tokens
            seq.prefill_end = prefill_len
            seq.status = "running"
            self.running.append(seq)
            admited.append(seq)
        return admited

    def schedule(self):
        # 返回本步新加入的 本步需要decode 需要回收的
        retired = self._retire_finished()
        admited = self.admit()
        return retired,self.running,admited

    @property
    def has_work(self):
        return bool(self.waiting or self.running)
