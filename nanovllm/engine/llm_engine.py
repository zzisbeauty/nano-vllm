import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs) # 创建 Config 实例，这会触发 __post_init__() 进行参数验证和 HuggingFace 配置加载

        # 这段代码创建 worker 进程用于张量并行，self.ps 和 self.events：存储进程和同步事件的列表
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)

        # 创建主进程的 ModelRunner（rank 0）: 负责模型推理和 KV Cache 物理内存管理
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id # 将 EOS token ID 保存到 config 中，供后续判断生成是否结束

        # 创建调度器: 管理请求队列和资源分配
        self.scheduler = Scheduler(config)

        # 注册退出清理函数
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq) # 添加到调度器的 waiting 队列

    def step(self):
        # 在 step() 方法的第一步,scheduler.schedule() 被调用， 即阶段 2: Scheduler 与 Sequence 的交互： 其内部 schedule() 实现了两阶段调度算法,优先处理 prefill,然后处理 decode:
        seqs, is_prefill = self.scheduler.schedule() # scheduled_seqs: list[Sequence] - 本次调度选中的序列列表,这些序列将被送入模型执行；is_prefill: bool - 标识本次是 prefill 阶段(True)还是 decode 阶段(False)
        # step() 的第二步调用 model_runner.call("run", seqs, is_prefill)，即阶段 3: ModelRunner 与 Sequence 的交互
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        print(token_ids)
        self.scheduler.postprocess(seqs, token_ids) # 阶段 4: 后处理与 Sequence 更新
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        num_tokens = sum(len(seq) for seq in seqs) if is_prefill else -len(seqs)
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        if use_tqdm:
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp) # 将 Sequence 添加到 schedule
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished(): # is_finished() 返回 True 当且仅当 scheduler.waiting 和 scheduler.running 两个队列都为空，否则一直执行下去
            t = perf_counter()
            output, num_tokens = self.step() # 核心步骤

            # # 添加实时日志  
            # for seq_id, token_ids in output:  
            #     # 将 token IDs 转换为文本  
            #     text = self.tokenizer.decode(token_ids)  
            #     print(f"\n[Sequence {seq_id} Completed]")  
            #     print(f"Token IDs: {token_ids}")  
            #     print(f"Decoded Text: {text}")  
                
            #     outputs[seq_id] = token_ids  
            #     if use_tqdm:  
            #         pbar.update(1)  


            if use_tqdm:
                if num_tokens > 0:
                    prefill_throughput = num_tokens / (perf_counter() - t)
                else:
                    decode_throughput = -num_tokens / (perf_counter() - t)
                pbar.set_postfix({
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                if use_tqdm:
                    pbar.update(1)
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        if use_tqdm:
            pbar.close()
        return outputs
