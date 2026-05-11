FROM nvcr.io/nvidia/pytorch:25.05-py3

RUN pip install --no-cache-dir tilelang>=0.1.9

WORKDIR /workspace
