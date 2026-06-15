FROM nvidia/cuda:13.0.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}
ENV HOME=/app
ENV HF_HOME=/app/.cache/huggingface
ENV MODEL_PATH=/models

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3.10-dev \
    gcc-12 \
    g++-12 \
    build-essential \
    ffmpeg \
    libsm6 \
    libxext6 \
    iptables \
    openssl \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-12 12 \
    && update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-12 12 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1

# pip install before ARG CONTAINER_UID so a UID change does not invalidate this layer
#
# fastapi is pinned < 0.137: fastapi 0.137.0 introduced the _IncludedRouter route
# type, which prometheus-fastapi-instrumentator 8.0.0 (a vLLM dep, used for /metrics)
# can't handle — it calls route.path on every route and raises AttributeError,
# turning EVERY request (incl. /health) into a 500 so the container never goes
# healthy. 0.136.3 lacks _IncludedRouter yet still allows starlette>=1.0, satisfying
# both the instrumentator (starlette>=1.0.0) and model-hosting-container-standards
# (starlette>=0.49.1). Revisit when a newer instrumentator handles _IncludedRouter.
RUN pip3 install --no-cache-dir --upgrade pip && \
    pip3 install --no-cache-dir \
    "vllm[audio]==0.20.0" \
    "fastapi[standard]==0.136.3" \
    "torch==2.11.0" \
    "nvidia-cutlass-dsl==4.4.2" \
    "flashinfer-cubin==0.6.8.post1" \
    "flashinfer-python==0.6.8.post1"

ARG CONTAINER_UID
RUN groupadd -o -g ${CONTAINER_UID} containeruser \
    && useradd -o -s /bin/nologin -u ${CONTAINER_UID} -g ${CONTAINER_UID} containeruser \
    && mkdir -p /app/.cache /tmp/app \
    && chown -R ${CONTAINER_UID}:${CONTAINER_UID} /app/.cache /tmp/app

ARG INCLUDE_TOOLS=true
RUN if [ "$INCLUDE_TOOLS" = "true" ]; then \
      apt-get update && apt-get install -y --no-install-recommends \
        curl dnsutils iputils-ping iproute2 netcat-openbsd traceroute wget \
      && rm -rf /var/lib/apt/lists/* \
      && setcap -r /usr/bin/ping; \
    fi

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

COPY healthcheck.py /healthcheck.py
COPY webui_proxy.py /app/webui_proxy.py
COPY webui.html /app/webui.html

ENTRYPOINT ["/entrypoint.sh"]
