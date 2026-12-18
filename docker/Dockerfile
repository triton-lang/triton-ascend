ARG CANN_BASE_IMAGE=swr.cn-southwest-2.myhuaweicloud.com/base_image/ascend-ci/cann:9.2.1-a3-ubuntu22.04-py3.10
FROM ${CANN_BASE_IMAGE}

ARG TORCH_NPU_VERSION=2.13.0

ARG APTMIRROR=http://mirrors.huaweicloud.com
ARG PIP_INDEX_URL=https://repo.huaweicloud.com/repository/pypi/simple
ARG PIP_TRUSTED_HOST=repo.huaweicloud.com
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

SHELL ["/bin/bash", "-c"]
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ="Asia/shanghai"

RUN sed -i "s|http://archive.ubuntu.com|${APTMIRROR}|g" /etc/apt/sources.list 2>/dev/null || true && \
    sed -i "s|http://security.ubuntu.com|${APTMIRROR}|g" /etc/apt/sources.list 2>/dev/null || true && \
    echo 'Acquire::Retries "5";' > /etc/apt/apt.conf.d/80-retries && \
    echo 'Acquire::http::Timeout "60";' >> /etc/apt/apt.conf.d/80-retries && \
    apt update && apt install --yes --no-install-recommends ca-certificates curl && \
    # Ubuntu 22.04 (jammy) archives only ship clang up to 15; clang 20 comes
    # from the official LLVM apt repository.
    curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key -o /etc/apt/trusted.gpg.d/apt.llvm.org.asc && \
    echo "deb http://apt.llvm.org/jammy/ llvm-toolchain-jammy-20 main" > /etc/apt/sources.list.d/llvm-toolchain.list && \
    for i in 1 2 3; do \
      apt update && apt install --yes --no-install-recommends --no-install-suggests \
      bash \
      ca-certificates \
      clang-20 \
      clang-format-20 \
      cmake \
      ccache \
      curl \
      git \
      gnupg \
      lld-20 \
      make \
      ninja-build \
      sudo \
      unzip \
      vim \
      wget \
      libzstd-dev \
      zlib1g-dev \
      && break \
      || { echo "apt attempt $i failed, retrying..."; sleep 10; [ $i -eq 3 ] && exit 1; }; \
    done && \
    apt clean && rm -rf /var/lib/apt/lists/* && \
    update-alternatives --install /usr/bin/clang clang /usr/bin/clang-20 100 && \
    update-alternatives --install /usr/bin/clang++ clang++ /usr/bin/clang++-20 100 && \
    update-alternatives --install /usr/bin/clang-format clang-format /usr/bin/clang-format-20 100 && \
    update-alternatives --install /usr/bin/lld lld /usr/bin/lld-20 100 && \
    update-ca-certificates

RUN mkdir -p /root/.config/pip && \
    echo -e "[global]\nindex-url = ${PIP_INDEX_URL}\ntrusted-host = ${PIP_TRUSTED_HOST}" > /root/.config/pip/pip.conf

COPY requirements.txt requirements_dev.txt ./

# A torch-npu post-release uses the same PyTorch base version.
RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install --timeout 600 \
      --find-links ${TORCH_INDEX_URL}/torch/ \
      "torch==${TORCH_NPU_VERSION%%.post*}+cpu"

RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install --timeout 300 -r requirements_dev.txt && \
    python3 -m pip install --timeout 300 -r requirements.txt && \
    python3 -m pip install torch-npu==${TORCH_NPU_VERSION}

WORKDIR /home/triton
