""" 只负责“哈希查表/登记/选择淘汰谁”，它不负责引用计数，也不负责真正回收块 """
import hashlib
from collections import OrderedDict

class PrefixCache:
    def __init__(self,block_size):
        self.block_size = block_size
        self.table = OrderedDict()      # hash -> block_id（左边最久没用，用于 LRU）
        self.inv = {}                   # block_id -> hash 

    # 计算哈希值 不仅计算自己的token，还需要带上parent的hash
    def _hash(self, parent_hash, tokens):
        h = hashlib.blake2b(digest_size=8)
        h.update(str(parent_hash).encode())
        h.update(b"\x00")
        h.update(",".join(map(str, tokens)).encode())
        return h.hexdigest()

    # 查找 返回命中块列表和命中token数
    def match(self,tokens):
        hits,parent = [],0
        for i in range(len(tokens) // self.block_size):
            chunk = tokens[i * self.block_size:(i+1) * self.block_size]
            h = self._hash(parent,chunk)
            bid = self.table.get(h)
            if bid is None:     # 当前哈希链断了，直接返回，不需要继续算了
                break
            parent = h
            hits.append(bid)
            self.table.move_to_end(h)       # 命中更新一下LRU 就是把这个h移到这个列表的末尾
        return hits,len(hits) * self.block_size

    # 注册，将整条序列里面写满的块记到缓存
    def register(self,tokens,block_ids):
        parent = 0
        for i in range(len(tokens) // self.block_size):
            chunk = tokens[i * self.block_size:(i+1) * self.block_size]
            h = self._hash(parent,chunk)
            self.table[h] = block_ids[i]
            self.inv[block_ids[i]] = h
            parent = h

    # 逐出最久没用的那一个
    def evict_one(self,protected=()):
        for h,bid in list(self.table.items()):
            if bid in protected:
                continue
            del self.table[h]
            if  self.inv.get(bid) == h:
                del self.inv[bid]
            return bid
        return None

    # 判断当前块是否还在缓存表里
    def has(self, block_id):
        return block_id in self.inv

    # 计算当前缓存表里面有多少个块
    def size(self):
        return len(self.table)