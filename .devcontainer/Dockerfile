ARG BASE_IMAGE=quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-910b-ubuntu24.04-py3.11
FROM ${BASE_IMAGE}

SHELL ["/bin/bash", "-c"]

# Match the common source-build defaults used by the project and CI where
# possible. Individual developers can override these variables in their shell.
ENV TRITON_BUILD_WITH_CCACHE=true \
    TRITON_BUILD_WITH_CLANG_LLD=true \
    TRITON_BUILD_PROTON=OFF \
    TRITON_APPEND_CMAKE_ARGS="-DTRITON_BUILD_UT=ON" \
    PIP_EXTRA_INDEX_URL=https://repo.huaweicloud.com/ascend/repos/pypi

WORKDIR /workspace/triton-ascend
