#!/bin/bash  
# 设置 HOME 环境变量  
export HOME=$HOME  
  
# 切换到项目目录  
cd ~/Desktop/nano-vllm  
  
# 停止并删除现有容器  
echo "停止并删除现有容器..."  
docker compose down  
  
# 启动新容器  
echo "启动新容器..."  
docker compose up -d  
  
# 检查容器状态  
if [ $? -eq 0 ]; then  
    echo "容器已启动,使用以下命令进入:"  
    echo "docker exec -it nano-vllm-inference bash"  
else  
    echo "容器启动失败,请检查日志:"  
    echo "docker-compose logs"  
fi
