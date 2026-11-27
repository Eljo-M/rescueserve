# RescueServe offline container image (CPU / AVX2 default; build with CUDA base for GPU)
FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake \
    ninja-build \
    g++ \
    pybind11-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

RUN pip install --no-cache-dir numpy fastapi uvicorn httpx pytest pybind11 matplotlib \
    && cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build -j$(nproc) \
    && ctest --test-dir build --output-on-failure

ENV PYTHONPATH=/app/python
EXPOSE 8000

CMD ["python3", "-m", "rescueserve.cli", "serve", "--host", "0.0.0.0", "--port", "8000", "--kv-dtype", "INT4"]
