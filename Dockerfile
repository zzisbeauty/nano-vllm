FROM stdcuda:12.4.1  
  
# 设置工作目录  
WORKDIR /workspace  
  
# # 安装系统依赖  
# RUN apt-get update && apt-get install -y \  
#     git \  
#     python3-pip \  
#     sudo \  
#     && rm -rf /var/lib/apt/lists/*  
  
# # 安装 Python 依赖  
# RUN pip3 install --no-cache-dir \  
#     torch \  
#     transformers \  
#     triton \  
#     flash-attn \  
#     tqdm \  
#     xxhash  
  
# 设置环境变量  
ENV PYTHONUNBUFFERED=1  
ENV CUDA_VISIBLE_DEVICES=0  
  
# 默认命令  
CMD ["bash"]