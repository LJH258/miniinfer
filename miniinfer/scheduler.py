import torch
""" 调度器的实现 """
class Scheduler:
    def __init__(self,block_manager,max_num_seq=8):
        self.block_manager = block_manager
        self.max_num_seq = max_num_seq
        self.running = []
        self.waiting = []

    def add(self,seq_id):
        self.waiting.append(seq_id)

    def _retire_finished(self):
        retired = [s for s in self.running if s.is_finished]
        if retired:
            for seq in retired:
                self.block_manager.free_seq(seq)
        return retired

    def admit(self):
        admited = []
        for seq in self.waiting:
            if (len(self.running) + len(admited)) > self.max_num_seq:
                break
            if not self.block_manager.can_allocate(seq.prompt_len):
                break
            self.waiting.remove(seq)
            # 给当前这个seq预留prefill需要的长度
            self.block_manager.alloc_seq(seq)
            self.block_manager.append(seq,seq.prompt_len)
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