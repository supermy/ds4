# 首次创建（命名且保留）
docker run --gpus all -it \
  --name ds4-dev \
  --shm-size=8g \
  -v /data/ai/ds4:/workspace \
  -v /data/ai/models/dsv4:/dsv4:ro \
  -v /mnt/shared_data/models:/models:ro \
  -v /data/cache:/root/.cache \
  -p 9999:8888 \
  -p 9009:6006 \
  -w /workspace \
  nvcr.io/nvidia/pytorch:25.05-py3

pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
pip config set global.trusted-host pypi.tuna.tsinghua.edu.cn

pip install tilelang>=0.1.9

# 后续反复启动（保留所有修改）
docker start -ai ds4-dev

# 停止但不删除
docker stop ds4-dev

# 测试环境：
docker exec -it ds4-dev bash