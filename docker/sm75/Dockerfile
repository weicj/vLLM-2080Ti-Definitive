ARG BASE_IMAGE
FROM ${BASE_IMAGE} AS runtime
USER root
ARG UPSTREAM_VERSION
ARG MAX_JOBS=2
ARG FORK_RELEASE

LABEL org.opencontainers.image.title="vLLM 2080 Ti Definitive Edition" \
      org.opencontainers.image.authors="github.com/weicj" \
      org.opencontainers.image.source="https://github.com/weicj/vLLM-2080Ti-Definitive" \
      org.opencontainers.image.licenses="Apache-2.0 AND MIT" \
      org.opencontainers.image.version="${FORK_RELEASE}" \
      io.github.weicj.vllm.upstream-version="${UPSTREAM_VERSION}"

COPY tools/flashqla_sm75_patches/ /tmp/flashqla-sm75/
COPY docker/sm75/flashqla-LICENSE /usr/share/doc/vllm-sm75/flashqla-LICENSE
COPY LICENSE /usr/share/doc/vllm-sm75/LICENSE

# Build against the exact Torch and CUDA shipped in the upstream image.
RUN set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    python3 -c 'import importlib.metadata as m, sys; assert m.version("vllm").split("+")[0] == sys.argv[1]' "$UPSTREAM_VERSION"; \
    TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS="$MAX_JOBS" python3 -c 'from torch.utils.cpp_extension import load; load(name="flash_qla_legacy_gdn", sources=["/tmp/flashqla-sm75/gdn_forward.cu"], build_directory="/tmp/flashqla-sm75", extra_cuda_cflags=["-O3"], extra_cflags=["-O3"])'; \
    install -m 0644 /tmp/flashqla-sm75/flash_qla_legacy_gdn.so "$site/flash_qla_legacy_gdn.so"; \
    install -m 0644 /tmp/flashqla-sm75/sm_legacy.py "$site/vllm_sm75_flashqla.py"; \
    python3 -c 'from vllm_sm75_flashqla import _validate_extension; import flash_qla_legacy_gdn; _validate_extension(flash_qla_legacy_gdn)'; \
    rm -rf /tmp/flashqla-sm75

RUN --mount=type=bind,source=docker/sm75/patches,target=/vllm-sm75-patches \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    for file in /vllm-sm75-patches/*.patch; do \
        patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < "$file"; \
    done

FROM scratch AS inkling-sources
ADD --checksum=sha256:0a9c5e743c075c728dea20c2d3fca1b23ac7da09324bcc4e74302c1a036ec6f1 \
    https://codeload.github.com/lvb-s/vllm-inkling-sm75/tar.gz/811e9b7f40fd9c6990a6b7ed2a1016ef050f0c36 /community.tar.gz
ADD --checksum=sha256:c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4 \
    https://raw.githubusercontent.com/vllm-project/vllm/a289c722dd59a0e74bf77e005a7077676c320f5c/LICENSE /upstream/LICENSE
ADD --checksum=sha256:3a2e4fb5da0bbd22fff2e79e94eaee799f31bb1716d572716122fa79806e9edc \
    https://raw.githubusercontent.com/vllm-project/vllm/a289c722dd59a0e74bf77e005a7077676c320f5c/vllm/models/inkling2/nvidia/ops/trtllm_bmm.cu /upstream/trtllm_bmm.cu
ADD --checksum=sha256:3a61c82dfb35c386e125dd96354b8ee600df7788cf9874e7af8169cb8764c018 \
    https://raw.githubusercontent.com/vllm-project/vllm/a289c722dd59a0e74bf77e005a7077676c320f5c/vllm/models/inkling2/speculator_config.py /upstream/speculator_config.py
ADD --checksum=sha256:d4747cae223f81bb8d18bee766a5f41e67484a65bd665534fdbc8dc7adabd7c1 \
    https://files.pythonhosted.org/packages/53/b5/19eaeed76d26248b8fe9276d2f9a4346e250fd7d2cfb0784ae4929d7efcc/humming_kernels-0.1.20-cp310-abi3-manylinux_2_28_x86_64.whl /

FROM runtime AS inkling-runtime
LABEL io.github.weicj.vllm.inkling-source="https://github.com/vllm-project/vllm/tree/a289c722dd59a0e74bf77e005a7077676c320f5c" \
      io.github.weicj.vllm.inkling-sm75-source="https://github.com/lvb-s/vllm-inkling-sm75/tree/811e9b7f40fd9c6990a6b7ed2a1016ef050f0c36"

RUN --mount=type=bind,from=inkling-sources,source=/,target=/inkling-sources \
    --mount=type=bind,source=docker/sm75/inkling,target=/inkling-patches \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    authors=/usr/share/doc/vllm-sm75; \
    community=vllm-inkling-sm75-811e9b7f40fd9c6990a6b7ed2a1016ef050f0c36; \
    tar -xf /inkling-sources/community.tar.gz -C "$site" --strip-components=2 \
        "$community/overlay/vllm/models/inkling2"; \
    install -m 0644 /inkling-sources/upstream/trtllm_bmm.cu "$site/vllm/models/inkling2/nvidia/ops/"; \
    install -m 0644 /inkling-sources/upstream/speculator_config.py "$site/vllm/models/inkling2/"; \
    tar -xOf /inkling-sources/community.tar.gz "$community/LICENSE" > "$authors/inkling-sm75-LICENSE"; \
    install -m 0644 /inkling-sources/upstream/LICENSE "$authors/inkling-upstream-LICENSE"; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /inkling-patches/inkling-v0.34.0.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /inkling-patches/inkling-dflash2.patch; \
    python3 -m pip install --no-deps --no-index --no-cache-dir /inkling-sources/humming_kernels-*.whl; \
    python3 -m compileall -q "$site/vllm/models/inkling2"

FROM scratch AS gguf-sources
ADD --checksum=sha256:b4279f2919c30a98e523b5527c6c62367e66f23ca59486abacf8523c7f6ddbf0 \
    https://codeload.github.com/vllm-project/vllm-gguf-plugin/tar.gz/497542d12327a67f806345438238ea702cadd824 /plugin.tar.gz

FROM runtime AS gguf-wheel
ARG MAX_JOBS
RUN --mount=type=bind,from=gguf-sources,source=/plugin.tar.gz,target=/tmp/plugin.tar.gz \
    --mount=type=bind,source=docker/sm75/qwen-flash/gguf/gguf_mmvq_skip_inactive.patch,target=/tmp/gguf-mmvq.patch \
    --mount=type=bind,source=docker/sm75/qwen-flash/gguf/gguf_sm75_iq2_dp4a.patch,target=/tmp/gguf-iq2-dp4a.patch \
    set -eux; \
    mkdir /tmp/gguf-plugin; \
    tar -xf /tmp/plugin.tar.gz --strip-components=1 -C /tmp/gguf-plugin; \
    patch --directory=/tmp/gguf-plugin --strip=1 --batch --forward --fuzz=0 < /tmp/gguf-mmvq.patch; \
    patch --directory=/tmp/gguf-plugin --strip=1 --batch --forward --fuzz=0 < /tmp/gguf-iq2-dp4a.patch; \
    TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS="$MAX_JOBS" \
        python3 -m pip wheel --no-deps --no-build-isolation -w /wheels /tmp/gguf-plugin

RUN --mount=type=bind,source=docker/sm75/deepseek-v41/sm75_gate_up.cu,target=/tmp/sm75_gate_up.cu \
    set -eux; \
    torch_include=$(python3 -c 'import importlib.util as u, pathlib as p; print(p.Path(u.find_spec("torch").origin).parent / "include")'); \
    gguf_csrc=/tmp/gguf-plugin/vllm_gguf_plugin/csrc; \
    nvcc -O3 -std=c++17 -arch=sm_75 -shared -Xcompiler -fPIC \
        -I"$torch_include" -I"$gguf_csrc" -I"$gguf_csrc/gguf" \
        /tmp/sm75_gate_up.cu -o /wheels/_sm75_gate_up.so

FROM inkling-runtime
LABEL io.github.weicj.vllm.gguf-plugin-source="https://github.com/vllm-project/vllm-gguf-plugin/tree/497542d12327a67f806345438238ea702cadd824"
RUN --mount=type=bind,from=gguf-wheel,source=/wheels,target=/wheels \
    --mount=type=bind,source=docker/sm75/qwen-flash,target=/flash-next \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /flash-next/runtime.patch; \
    install -m 0644 /flash-next/serve.py "$site/vllm_sm75_flash_next.py"; \
    install -m 0644 /flash-next/kv_spill.py "$site/vllm/v1/worker/gguf_kv_spill.py"; \
    bash /flash-next/install-gguf.sh "$site" /wheels/*.whl; \
    python3 -m compileall -q "$site/vllm/models/qwen4_exp" "$site/vllm_gguf_plugin" "$site/vllm_sm75_flash_next.py"

RUN --mount=type=bind,source=docker/sm75/deepseek-v41,target=/deepseek-v41 \
    --mount=type=bind,from=gguf-wheel,source=/wheels/_sm75_gate_up.so,target=/tmp/_sm75_gate_up.so \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /deepseek-v41/runtime.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /deepseek-v41/performance.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /deepseek-v41/prefix-cache.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /deepseek-v41/dspark.patch; \
    install -m 0644 /deepseek-v41/checkpoint.py "$site/vllm_gguf_plugin/deepseek_v41_checkpoint.py"; \
    install -m 0644 /deepseek-v41/loader.py "$site/vllm_gguf_plugin/deepseek_v41_loader.py"; \
    install -m 0644 /deepseek-v41/sm75_gate_up.py "$site/vllm_gguf_plugin/quantization/sm75_gate_up.py"; \
    install -m 0644 /tmp/_sm75_gate_up.so "$site/vllm_gguf_plugin/quantization/_sm75_gate_up.so"; \
    for module in sm75_attention sm75_engram sm75_mhc sm75_rope sparse_mla_sm75 sparse_mla_prefill sparse_index_prefill sparse_index_decode; do \
        install -m 0644 "/deepseek-v41/$module.py" "$site/vllm/models/deepseek_v41/nvidia/"; \
    done; \
    python3 -m compileall -q "$site/vllm/models/deepseek_v41" \
        "$site/vllm_gguf_plugin/deepseek_v41_checkpoint.py" "$site/vllm_gguf_plugin/deepseek_v41_loader.py" \
        "$site/vllm_gguf_plugin/quantization/sm75_gate_up.py"

# Qwen4 checkpoint registration from vllm/vllm-openai:qwen4 (f247de72).
RUN --mount=type=bind,source=docker/sm75/qwen4,target=/qwen4-patches \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/checkpoint.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/dflash2.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/kv-page-rebind.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/qsa-sm75.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/qsa-sm75-cublas-prefill-indexer.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/qsa-sm75-wmma-sparse-attention.patch

# Prebuild the QSA SM75 WMMA attention extension at image build time and
# install it into site-packages, so runtime startup only imports the cached
# .so: the loader prefers a plain `import qsa_attn_sm75` and compiles from
# source only when the prebuilt module is missing. Building under /tmp
# keeps the build tree out of the image layers and out of $HOME.
#
# Keep the extra_cuda_cflags / extra_cflags in the load() call below in sync
# with qsa_attn_sm75_loader.py (vllm/models/qwen4_exp/nvidia/ops/): the loader
# compiles the very same qsa_attn_sm75.cu on its runtime fallback path, and
# mismatched gencode / opt flags would make the prebuilt and fallback builds
# diverge. The loader carries a matching reminder.
ARG MAX_JOBS=2
RUN set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    mkdir -p /tmp/qsa-attn-sm75; \
    QSA_SRC="$site/vllm/models/qwen4_exp/nvidia/ops/qsa_attn_sm75.cu" \
    TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS="$MAX_JOBS" \
    python3 -c 'import os; from torch.utils.cpp_extension import load; load(name="qsa_attn_sm75", sources=[os.environ["QSA_SRC"]], build_directory="/tmp/qsa-attn-sm75", extra_cuda_cflags=["-gencode=arch=compute_75,code=sm_75", "-O3", "-std=c++20", "--use_fast_math"], extra_cflags=["-O3"])'; \
    install -m 0644 /tmp/qsa-attn-sm75/qsa_attn_sm75.so "$site/qsa_attn_sm75.so"; \
    python3 -c 'import torch, qsa_attn_sm75; from vllm.models.qwen4_exp.nvidia.ops.qsa_attn_sm75_loader import _validate_extension; _validate_extension(qsa_attn_sm75)'; \
    rm -rf /tmp/qsa-attn-sm75
