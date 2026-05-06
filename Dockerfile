FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

WORKDIR /app

# 安装依赖
RUN pip install --no-cache-dir runpod pandas transformers huggingface_hub

# 复制你的代码
COPY handler.py .

# 启动命令
CMD ["python", "handler.py"]
