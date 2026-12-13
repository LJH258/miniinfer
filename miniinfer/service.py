""" 
RequestBridge + EngineLoop
 """
import threading
import time

# 请求和队列的登记表
"""  当HTTP请求进来的时候，FASTAPI会调用asyncio.Queue，并且调用register 将这个seq_id和这个asyncio.Queue绑定起来 """
class RequestBridge:
    def __init__(self):
        self.queue = {}     # seq_id -> asyncio.Queue
        self.loop = None    # 引擎线程要依靠这个跨线程推送数据

    def register(self,seq_id,q):
        self.queue[seq_id] = q

    def push(self,seq_id,token):
        q = self.queue.get(seq_id)      # asyncio.Queue
        if q is not None:
            # 保证线程安全，不能让引擎线程直接推送数据
            self.loop.call_soon_threadsafe(q.put_nowait,token)

    def finish(self,seq_id):
        q = self.queue.pop(seq_id,None)
        if q is not None:
            self.loop.call_soon_threadsafe(q.put_nowait,None)   # None 结束哨兵

""" 
后台的循环线程
任务是跑一步 -> 分发新tokens -> 回收久线程
这里还必须要开一个后台的独立线程，因为step是同步阻塞的
"""  
class EngineLoop:
    def __init__(self,engine,bridge,scheduler):
        self.engine = engine
        self.bridge = bridge
        self.scheduler = scheduler
        self._running = False       # 后台线程的启动标志
        self.thread = None          
        # 记录每个seq已经推送到前端的token数量
        self.pushed = {}

    # 启动后台线程
    def start(self):
        self._running = True
        # 线程启动之后，执行的是这个_run这个方法
        self.thread = threading.Thread(target=self._run,daemon = True)
        self.thread.start()
    # 停止后台线程
    def stop(self):
        self._running = False
        if self.thread:
            self.thread.join()      # 阻塞线程

    def _run(self):
        # 后台线程的主循环
        while self._running:
            # 判断调度器是否在工作
            if not self.scheduler.has_work:
                time.sleep(0.001)
                continue

            try:
                # admitted: 刚进来的 (需要 prefill)
                # active: 正在跑的 (需要 decode)
                # retired: 刚刚结束的
                admited,active,retired = self.engine.step()
            except Exception as e:
                # 不能只 continue：如果是块耗尽这类持续性错误，下一步还会同样失败，
                # 那个 seq 会永远留在 running 里，客户端就永久挂住了。
                # 这里降级处理：把在跑的请求全部标记失败，下一步它们会被回收、块也会还回来。
                print(f"引擎步进崩溃: {type(e).__name__}: {e} -> 回收当前所有 running")
                try:
                    for s in list(self.engine.scheduler.running):
                        if not s.is_finished:
                            s.finish("engine_error")
                except Exception as e2:
                    print(f"回收也失败了: {type(e2).__name__}: {e2}")
                time.sleep(0.005)
                continue

            # 分发新tokens，需要把admited和active两个队列都合并起来，因为prefill阶段结束之后，已经产生了一个新tokne
            involed = {s.seq_id:s for s in admited + active}

            for seq_id,seq in involed.items():
                # 获取当前seq已经推送到前端token的索引
                start_idx = self.pushed.get(seq_id,0)   # 默认值补0
                # 从当前seq的output_ids里面拿到新产生的token
                new_tokens = seq.output_ids[start_idx:]

                # 逐个推送给前端
                for token in new_tokens:
                    self.bridge.push(seq_id,token)

                # 更新进度记录
                self.pushed[seq_id] = len(seq.output_ids)
            """ 
            一个seq在prefill阶段结束之后,pushed里面还没有这个seq的信息,
            start_idx就得0,之后new_tokens就是1个,推送之后,更新进度记录之后,
            pushed里面才有当前这个序列得信息 
            """
            # 回收结束的序列
            for seq in retired:
                self.bridge.finish(seq.seq_id)
                self.pushed.pop(seq.seq_id,None)

        
