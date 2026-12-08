import torch

""" 请求类 """
class Sequence:
    def __init__(self,seq_id,prompt_ids,max_token):
        self.seq_id = seq_id
        self.prompt_ids = list(prompt_ids)  # prefill阶段使用，prompt_ids是token列表
        self.output_ids = []        
        self.max_token = max_token
        self.status = "waiting"             # 请求序列状态：waiting / running / finished
        self.finish_reason= None            # 结束原因 eos / max_token

    @property
    def prompt_len(self):
        return len(self.prompt_ids)

    @property
    def output_len(self):
        return len(self.output_ids)

    @property
    def last_token(self):
        """ 下一步 decode 的输入 token 是什么 """
        return self.output_ids[-1] if self.output_ids else self.prompt_ids[-1]

    @property
    def is_finished(self):
        return self.status == " finished"

    def append_token(self,token_id):
        self.output_ids.append(int(token_id))

    def finish(self,reason):
        self.status = "finished"
        self.finish_reason = reason

    def __repr__(self):
        return f"Seq#{self.seq_id}({self.status}, {self.num_generated}/{self.max_tokens})"