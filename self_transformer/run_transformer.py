import torch  
from transformer import Transformer  
  
# 初始化模型  
model = Transformer(  
    embed_dim=512,  
    src_vocab_size=10000,  
    target_vocab_size=10000,  
    seq_len=100,  
    num_blocks=6,  
    expansion_factor=4,  
    heads=8,  
    dropout=0.1,  
    pad_token_id=0  
)  
  
# 准备输入序列 (0 = padding token)  
source = torch.tensor([[1, 2, 3, 4, 0, 0]])  # 源序列  
target = torch.tensor([[5, 6, 7, 0, 0, 0]])  # 目标序列  
  
# 前向传播 - 自动处理 mask  
logits = model(source, target)  
print(f"输出形状: {logits.shape}")  # (1, 6, 10000)