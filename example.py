import os
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer



import torch._dynamo  
torch._dynamo.config.suppress_errors = True  
  
# 或者完全禁用 torch.compile  
import torch  
torch.compiler.disable()  
  


def main():
    path = os.path.expanduser("/models/qwen3-0.6B")
    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    sampling_params = SamplingParams(temperature=0.6, max_tokens=1024)
    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
        "我北京天安门",
        "我的故乡在哈尔滨阿城区"
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]

    # 阶段 1: 请求接收与 Sequence 创建; 加入调度器: self.scheduler.add(seq) 将 Sequence 添加到 Scheduler.waiting 队列
    outputs = llm.generate(prompts, sampling_params)
    # 在 generate() 方法返回后 打印日志
    for i, output in enumerate(outputs):  
        token_ids = output['token_ids']  
        text = output['text']  
        print(f"\nSequence {i+1}:")  
        print(f"Token IDs: {token_ids}")  
        print(f"Generated text: {text}")

    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")


if __name__ == "__main__":
    main()
