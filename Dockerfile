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
RUN pip3 install --no-cache-dir --upgrade pip && \
    pip3 install --no-cache-dir \
    "vllm[audio]==0.20.0" \
    "torch==2.11.0" \
    "nvidia-cutlass-dsl==4.4.2" \
    "flashinfer-cubin==0.6.8.post1" \
    "flashinfer-python==0.6.8.post1"

ARG CONTAINER_UID
RUN groupadd -g ${CONTAINER_UID} containeruser \
    && useradd -s /bin/nologin -u ${CONTAINER_UID} -g ${CONTAINER_UID} containeruser \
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
