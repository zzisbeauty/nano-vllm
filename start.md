# 关键配置参数

参数	说明	默认值
enforce_eager	禁用 CUDA Graph(便于调试)	False
tensor_parallel_size	GPU 并行数量	1
temperature	生成随机性(必须 > 0)	1.0
max_tokens	最大生成 token 数	64


# 项目提供了 example.py 作为快速入门示例

修改 example.py 中的模型路径 python3 example.py

- use model qwen3-0.6b


# 自定义推理脚本

```python
from nanovllm import LLM, SamplingParams  
from transformers import AutoTokenizer  
  
# 使用容器内的模型路径  
path = "/models/Qwen3-0.6B/"  
tokenizer = AutoTokenizer.from_pretrained(path)  
llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)  
  
# 配置生成参数  
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)  
  
# 准备提示词  
prompts = ["介绍一下你自己", "列出100以内的所有质数"]  
prompts = [  
    tokenizer.apply_chat_template(  
        [{"role": "user", "content": prompt}],  
        tokenize=False,  
        add_generation_prompt=True,  
    )  
    for prompt in prompts  
]  
  
# 执行推理  
outputs = llm.generate(prompts, sampling_params)  
  
# 查看结果  
for prompt, output in zip(prompts, outputs):  
    print(f"\n提示: {prompt}")  
    print(f"回复: {output['text']}")
```

# 运行基准测试脚本

python3 bench.py

这会测试系统的吞吐量性能,在您的 RTX 3090 上应该能获得比官方基准测试更好的性能。
