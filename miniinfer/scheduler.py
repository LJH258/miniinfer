import torch
""" 调度器的实现 """
class Scheduler:
    def __init__(self,block_manager,max_num_seqs=8):
        self.block_manager = block_manager
        self.max_num_seqs = max_num_seqs
        self.running = []
        self.waiting = []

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
            if not self.block_manager.can_allocate(seq.prompt_len):
                break
            self.waiting.remove(seq)
            # 给当前这个seq预留prefill需要的长度
            self.block_manager.alloc_seq(seq.seq_id)
            self.block_manager.append(seq.seq_id,seq.prompt_len)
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
