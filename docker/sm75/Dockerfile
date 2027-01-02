ARG BASE_IMAGE=docker.io/vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484
FROM ${BASE_IMAGE} AS runtime
USER root
ARG UPSTREAM_VERSION
ARG MAX_JOBS=2
ARG FORK_RELEASE
ARG RUNTIME_FINGERPRINT=unknown

LABEL org.opencontainers.image.title="vLLM 2080 Ti Definitive Edition" \
      org.opencontainers.image.authors="github.com/weicj" \
      org.opencontainers.image.source="https://github.com/weicj/vLLM-2080Ti-Definitive" \
      org.opencontainers.image.licenses="Apache-2.0 AND MIT" \
      org.opencontainers.image.version="${FORK_RELEASE}" \
      io.github.weicj.vllm.upstream-version="${UPSTREAM_VERSION}" \
      io.github.weicj.vllm.runtime-fingerprint="${RUNTIME_FINGERPRINT}"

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

LABEL io.github.weicj.vllm.thinking-history="1"
RUN --mount=type=bind,source=docker/sm75/patches/chat,target=/chat-patches \
    --mount=type=bind,source=docker/sm75/patches/shared,target=/vllm-sm75-patches \
    --mount=type=bind,source=docker/sm75/runtime/shared,target=/vllm-sm75-runtime \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    for file in /vllm-sm75-patches/*.patch; do \
        patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < "$file"; \
    done; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /chat-patches/thinking-history.patch; \
    install -m 0644 /vllm-sm75-runtime/thinking_history.py "$site/vllm/renderers/"; \
    install -m 0644 /vllm-sm75-runtime/prefix_cache_scope.py \
        "$site/vllm/v1/kv_offload/prefix_cache_scope.py"; \
    python3 -m compileall -q \
        "$site/vllm/renderers/base.py" "$site/vllm/renderers/thinking_history.py" \
        "$site/vllm/config/vllm.py" \
        "$site/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py" \
        "$site/vllm/v1/kv_offload/prefix_cache_scope.py"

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
    --mount=type=bind,source=docker/sm75/patches/inkling,target=/inkling-patches \
    --mount=type=bind,source=docker/sm75/patches/humming/humming-nvfp4-gemm2.patch,target=/humming-nvfp4-gemm2.patch \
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
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /inkling-patches/inkling-runtime.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /inkling-patches/inkling-dflash2.patch; \
    python3 -m pip install --no-deps --no-index --no-cache-dir /inkling-sources/humming_kernels-*.whl; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /humming-nvfp4-gemm2.patch; \
    python3 -m compileall -q "$site/vllm/models/inkling2"

FROM scratch AS gguf-sources
ADD --checksum=sha256:b4279f2919c30a98e523b5527c6c62367e66f23ca59486abacf8523c7f6ddbf0 \
    https://codeload.github.com/vllm-project/vllm-gguf-plugin/tar.gz/497542d12327a67f806345438238ea702cadd824 /plugin.tar.gz

FROM runtime AS gguf-wheel
ARG MAX_JOBS
RUN --mount=type=bind,from=gguf-sources,source=/plugin.tar.gz,target=/tmp/plugin.tar.gz \
    --mount=type=bind,source=docker/sm75/patches/qwen-flash/gguf/gguf_mmvq_skip_inactive.patch,target=/tmp/gguf-mmvq.patch \
    --mount=type=bind,source=docker/sm75/patches/qwen-flash/gguf/gguf_sm75_iq2_dp4a.patch,target=/tmp/gguf-iq2-dp4a.patch \
    set -eux; \
    mkdir /tmp/gguf-plugin; \
    tar -xf /tmp/plugin.tar.gz --strip-components=1 -C /tmp/gguf-plugin; \
    patch --directory=/tmp/gguf-plugin --strip=1 --batch --forward --fuzz=0 < /tmp/gguf-mmvq.patch; \
    patch --directory=/tmp/gguf-plugin --strip=1 --batch --forward --fuzz=0 < /tmp/gguf-iq2-dp4a.patch; \
    TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS="$MAX_JOBS" \
        python3 -m pip wheel --no-deps --no-build-isolation -w /wheels /tmp/gguf-plugin

RUN --mount=type=bind,source=docker/sm75/runtime/deepseek-v41/sm75_gate_up.cu,target=/tmp/sm75_gate_up.cu \
    set -eux; \
    torch_include=$(python3 -c 'import importlib.util as u, pathlib as p; print(p.Path(u.find_spec("torch").origin).parent / "include")'); \
    gguf_csrc=/tmp/gguf-plugin/vllm_gguf_plugin/csrc; \
    nvcc -O3 -std=c++17 -arch=sm_75 -shared -Xcompiler -fPIC \
        -I"$torch_include" -I"$gguf_csrc" -I"$gguf_csrc/gguf" \
        /tmp/sm75_gate_up.cu -o /wheels/_sm75_gate_up.so

FROM scratch AS marlin-sources
ADD --checksum=sha256:d34df355804b31cb1f7d0aaadc7bbded1df2cece1427c6f43c1fee9ebadec0af \
    https://codeload.github.com/vllm-project/vllm/tar.gz/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca /vllm.tar.gz

FROM inkling-runtime AS standard-runtime
LABEL io.github.weicj.vllm.gguf-plugin-source="https://github.com/vllm-project/vllm-gguf-plugin/tree/497542d12327a67f806345438238ea702cadd824"
RUN --mount=type=bind,from=gguf-wheel,source=/wheels,target=/wheels \
    --mount=type=bind,source=docker/sm75/runtime/qwen-flash,target=/flash-next \
    --mount=type=bind,source=docker/sm75/patches/qwen-flash,target=/flash-next-patches \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /flash-next-patches/runtime.patch; \
    install -m 0644 /flash-next/serve.py "$site/vllm_sm75_flash_next.py"; \
    install -m 0644 /flash-next/kv_spill.py "$site/vllm/v1/worker/gguf_kv_spill.py"; \
    bash /flash-next/install-gguf.sh "$site" /wheels/*.whl /flash-next-patches/gguf; \
    python3 -m compileall -q "$site/vllm/models/qwen4_exp" "$site/vllm_gguf_plugin" "$site/vllm_sm75_flash_next.py"

RUN --mount=type=bind,source=docker/sm75/runtime/deepseek-v41,target=/deepseek-v41 \
    --mount=type=bind,source=docker/sm75/patches/deepseek-v41,target=/deepseek-v41-patches \
    --mount=type=bind,from=gguf-wheel,source=/wheels/_sm75_gate_up.so,target=/tmp/_sm75_gate_up.so \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /deepseek-v41-patches/runtime.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /deepseek-v41-patches/performance.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /deepseek-v41-patches/prefix-cache.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /deepseek-v41-patches/dspark.patch; \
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
# qsa.py patch order: nvfp4-kv, then fp16-kv (if present), then
# kv-scale-calibration, then compact-prefix-cache. kv-scale-calibration only
# touches the FP8 scale/decode paths; if fp16-kv is present, it applies before
# kv-scale-calibration (its dtype-guard hunks do not touch the FP8 scale code).
RUN --mount=type=bind,source=docker/sm75/patches/qwen4,target=/qwen4-patches \
    --mount=type=bind,source=docker/sm75/runtime/qwen4/nvidia,target=/qwen4-runtime/nvidia \
    --mount=type=bind,source=docker/sm75/runtime/qwen4,target=/qwen4-runtime \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/checkpoint.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/engram-exact-pinned.patch; \
    install -m 0644 /qwen4-runtime/exact_pinned.py "$site/vllm/models/qwen4_exp/common/"; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/dflash2.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/kv-page-rebind.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/qsa-sm75.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/looped.patch; \
    install -m 0644 /qwen4-runtime/looped.py /qwen4-runtime/loopedqwen-LICENSE "$site/vllm/models/qwen4_exp/nvidia/"; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/sm75-performance.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/gdn-fused-fragments.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/gdn-strided-verify.patch; \
    install -m 0644 /qwen4-runtime/sm75_fused_fragments.py "$site/vllm/model_executor/layers/"; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/qsa-sm75-cublas-paged-wmma.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/nvfp4-kv.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/fp16-kv.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/kv-scale-calibration.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/compact-prefix-cache.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/moe-topk.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /qwen4-patches/dflash2-pp2.patch; \
    install -m 0644 /qwen4-runtime/moe_topk.py "$site/vllm/models/qwen4_exp/nvidia/"; \
    install -m 0644 /qwen4-runtime/qsa_sm75_prefill.py /qwen4-runtime/qsa_sm75_wmma.py \
        /qwen4-runtime/qsa_direct_dcp_fp32.py /qwen4-runtime/nvidia/qsa_kv_scale.py \
        "$site/vllm/models/qwen4_exp/nvidia/"; \
    install -d /opt/qwen4-kv-scales; \
    install -m 0644 /qwen4-runtime/kv_scales/*.json /opt/qwen4-kv-scales/; \
    install -m 0644 /qwen4-runtime/qsa_sm75_paged.py /qwen4-runtime/qsa_nvfp4.py \
        /qwen4-runtime/qsa_sm75_indexer.py "$site/vllm/models/qwen4_exp/nvidia/ops/"; \
    if ! cmp -s "$site/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py" \
        /qwen4-runtime/qsa_indexer_det_topk_base.py; then \
        echo "ERROR: patched ops/qsa_indexer.py no longer matches qsa_indexer_det_topk_base.py; a qwen4 patch changed the base file. Rebase qsa_indexer_det_topk.py and refresh the baseline snapshot instead of silently overwriting future patches." >&2; \
        exit 1; \
    fi; \
    install -m 0644 /qwen4-runtime/qsa_indexer_det_topk.py \
        "$site/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py"; \
    TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS="$MAX_JOBS" python3 /qwen4-runtime/build-sm75.py "$site"; \
    python3 -c 'import vllm.models.qwen4_exp.nvidia.qsa_kv_scale as k; assert k.SCALE_FILE_SCHEMA == "qwen4_fp8_kv_scales_v1"; print("qsa_kv_scale import OK", k.SCALE_FILE_SCHEMA)'; \
    python3 -c 'import json, pathlib; from vllm.models.qwen4_exp.nvidia import qsa_kv_scale as k; d = pathlib.Path("/opt/qwen4-kv-scales"); m = json.loads((d / "manifest.json").read_text()); assert m["schema"] == "qwen4_kv_scale_manifest_v1" and len(m["models"]) >= 4; entries = [(e, e.get("expected_layers")) for e in m["models"]]; assert all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for _, n in entries); [k.load_scale_file(str(d / e["file"]), n) for e, n in entries]; print("default Qwen4 KV scales OK", len(m["models"]))'; \
    python3 -c 'import vllm.models.qwen4_exp.nvidia.qsa_sm75_prefill; print("qsa_sm75_prefill import OK")'; \
    test -f "$site/vllm/models/qwen4_exp/nvidia/ops/qsa_det_topk.so"; \
    python3 -c 'import vllm.models.qwen4_exp.nvidia.ops.qsa_indexer as m; assert "_qsa_det_topk" not in m.__dict__; op = m._get_qsa_det_topk(); assert callable(op.canonicalize_topk); assert op.API_VERSION == 2; assert op.API_CONTRACT == "qsa_det_topk.v2"; assert op.FAILURE_SENTINEL == -1; assert op.SUPPORTS_FAILURE_SENTINEL is True; print("qsa_indexer import + qsa_det_topk ABI smoke OK:", op.API_VERSION, op.API_CONTRACT)'; \
    python3 -m compileall -q "$site/vllm/models/qwen4_exp/common" \
        "$site/vllm/models/qwen4_exp/nvidia" \
        "$site/vllm/model_executor/layers/sm75_fused_fragments.py" \
        "$site/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py" \
        "$site/vllm/third_party/flash_linear_attention/ops/fused_sigmoid_gating.py"

# Fuse the NVFP4 weight and router scales before the SM75 FP16 conversion.
RUN --mount=type=bind,from=marlin-sources,source=/vllm.tar.gz,target=/vllm.tar.gz \
    --mount=type=bind,source=docker/sm75/runtime/marlin,target=/marlin \
    --mount=type=bind,source=docker/sm75/patches/marlin,target=/marlin-patches \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    work=$(mktemp -d); \
    tar -xzf /vllm.tar.gz --directory="$work" --strip-components=1 --wildcards '*/csrc/*' '*/LICENSE'; \
    MARLIN_EPILOGUE_PATCH=/marlin-patches/epilogue.patch TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS="$MAX_JOBS" python3 /marlin/build.py \
        "$work" "$work/build" "$site/_vllm_sm75_nvfp4_marlin.so"; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /marlin-patches/runtime.patch; \
    install -m 0644 /marlin/vllm_sm75_marlin.py "$site/vllm_sm75_marlin.py"; \
    install -m 0644 "$work/LICENSE" /usr/share/doc/vllm-sm75/marlin-upstream-LICENSE; \
    python3 -c 'from vllm_sm75_marlin import nvfp4_moe_gemm'; \
    rm -rf "$work"

# DSpine2 draft executor for the Qwen4 b8 checkpoint on SM75.
RUN --mount=type=bind,source=docker/sm75/patches/qwen4/dspine2,target=/dspine2-patches \
    --mount=type=bind,source=docker/sm75/runtime/qwen4/dspine2,target=/dspine2-runtime \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /dspine2-patches/runtime.patch; \
    draft="$site/vllm/models/qwen4_exp/nvidia/dspine2"; \
    install -d "$draft"; \
    install -m 0644 /dspine2-runtime/checkpoint.py /dspine2-runtime/config.py /dspine2-runtime/kernels.py \
        /dspine2-runtime/model.py /dspine2-runtime/worker.py "$draft/"; \
    install -m 0644 /dspine2-runtime/registry.py "$site/vllm/model_executor/models/qwen4_dspine2.py"; \
    install -m 0644 /dspine2-runtime/LICENSE /usr/share/doc/vllm-sm75/tencent-dspine-LICENSE; \
    python3 -m compileall -q "$draft"

# Muse-Glimmer 1.5 uses the vLLM 0.34 runtime. Keep its weight and KV
# extensions in the default image so Muse does not require the NemoChonk image.
RUN --mount=type=bind,source=docker/sm75/patches/muse,target=/muse-patches \
    --mount=type=bind,source=docker/sm75/runtime/muse,target=/muse-runtime \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    install -m 0644 /muse-runtime/fractional_q4.py \
        "$site/vllm/model_executor/layers/quantization/fractional_q4.py"; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /muse-patches/fractional-q4-quantization.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /muse-patches/muse-glimmer.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /muse-patches/vision-fp16-range.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /muse-patches/vision-mlp-tp.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /muse-patches/dflash-embedding.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /muse-patches/dflash2-quantized-residual.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /muse-patches/int4-group32-kv.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /muse-patches/int4-group32-registration.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /muse-patches/fractional-q4-registration.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /muse-patches/muse-glimmer-compat.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /muse-patches/dflash-swa-pages.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /muse-patches/modelopt-nvfp4.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /muse-patches/nvfp4-kv-triton.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /muse-patches/flashinfer-nvfp4-sm75.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /muse-patches/int4-kv-flashinfer-prefill.patch; \
    install -m 0644 /muse-runtime/muse_nvfp4.py "$site/vllm/model_executor/models/"; \
    install -m 0644 /muse-runtime/int4_group32.py /muse-runtime/int4_fi_prefill.py "$site/vllm/v1/attention/ops/"; \
    python3 -m compileall -q \
        "$site/vllm/model_executor/layers/quantization/fractional_q4.py" \
        "$site/vllm/model_executor/models/muse_glimmer.py" \
        "$site/vllm/model_executor/models/muse_nvfp4.py" \
        "$site/vllm/envs.py" \
        "$site/vllm/v1/attention/backends/flashinfer.py" \
        "$site/vllm/v1/attention/ops/int4_fi_prefill.py" \
        "$site/vllm/v1/attention/ops/int4_group32.py" \
        "$site/vllm/v1/attention/ops/triton_unified_attention.py" \
        "$site/vllm/v1/attention/backends/triton_attn.py" \
        "$site/vllm/v1/core/kv_cache_planning.py" \
        "$site/vllm/v1/core/sched/scheduler.py" \
        "$site/vllm/model_executor/models/qwen3_dflash.py" \
        "$site/vllm/model_executor/models/qwen3_dflash2.py" \
        "$site/vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py"; \
    python3 -c 'from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model; from vllm.model_executor.models.muse_nvfp4 import PackedMuseEmbedding; from vllm.v1.attention.backends.flashinfer import FlashInferBackend; from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend'

# SM75 Muse decode kernels adapted from finty1k0's PR #318.
# Keep these kernels in the default runtime so every shipped Muse profile uses
# the same vLLM 0.34/CUDA 13.0 image.
FROM standard-runtime AS muse-runtime
RUN --mount=type=bind,source=docker/sm75/patches/muse,target=/muse-patches \
    --mount=type=bind,source=docker/sm75/runtime/muse,target=/muse-runtime \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /muse-patches/fast-runtime.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /muse-patches/dflash-pipeline.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /muse-patches/int4-g32-gqa-mma.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /muse-patches/w4a8-runtime.patch; \
    bash /muse-runtime/build.sh "$site"; \
    python3 -c 'from vllm_sm75_muse import muse_embed, muse_fast; from vllm.v1.attention.ops.int4_g32_gqa_mma import get_ext; assert get_ext() is not None'

FROM muse-runtime AS default-runtime

# General per-request activation steering for Muse-Glimmer and Qwen4Exp, plus
# the trace-replay max-model-len guard. Applied after the model patches so the
# hunks see the final runtime sources.
RUN --mount=type=bind,source=docker/sm75/patches/steering,target=/steering \
    --mount=type=bind,source=docker/sm75/patches/sampling/trace-replay-max-len.patch,target=/trace-replay-max-len.patch \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /steering/activation-steering.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /trace-replay-max-len.patch; \
    python3 -m compileall -q \
        "$site/vllm/activation_steering.py" \
        "$site/vllm/envs.py" \
        "$site/vllm/forward_context.py" \
        "$site/vllm/compilation/decorators.py" \
        "$site/vllm/v1/core/kv_cache_utils.py" \
        "$site/vllm/v1/engine/input_processor.py" \
        "$site/vllm/v1/request.py" \
        "$site/vllm/v1/worker/gpu/cudagraph_utils.py" \
        "$site/vllm/v1/worker/gpu/input_batch.py" \
        "$site/vllm/v1/worker/gpu/model_runner.py" \
        "$site/vllm/v1/worker/gpu/states.py" \
        "$site/vllm/v1/worker/gpu/sample/trace_replay.py" \
        "$site/vllm/model_executor/models/muse_glimmer.py" \
        "$site/vllm/sampling_params.py" \
        "$site/vllm/models/qwen4_exp/nvidia/model.py"; \
    python3 -c 'from vllm.activation_steering import ActivationSteeringRegistry, parse_activation_steering_xargs'

# Humming's SM75 INT32 accumulator epilogue must apply channel scales before
# narrowing to FP16; otherwise representable INT8 outputs overflow to inf.
# Keep this final layer small so existing runtime stages remain cached.
RUN --mount=type=bind,source=docker/sm75/patches/humming/humming-int8-epilogue-scale.patch,target=/humming-int8-epilogue-scale.patch \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /humming-int8-epilogue-scale.patch

# Humming SM75 Stream-K FP16 partial sums must be accumulated in slice order;
# atomics otherwise depend on CTA completion order and make greedy logprobs
# drift between runs. Keep this small layer shared by every generic route.
RUN --mount=type=bind,source=docker/sm75/patches/humming/humming-stream-k-order.patch,target=/humming-stream-k-order.patch \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /humming-stream-k-order.patch; \
    grep -q 'use_atomic_stream_k' "$site/humming/include/humming/epilogue/gmem_writer.cuh"; \
    grep -q 'use_atomic_stream_k' "$site/humming/include/humming/epilogue/pipeline.cuh"

# Generic SM75 W4/W8 x INT8-activation linear backend. The operator package is
# model-agnostic; the patch registers the explicit `sm75_wint8` config and lets
# eligible SM75 FP16 Humming W8/W4 INT8-activation layers opt into it automatically.
RUN --mount=type=bind,source=docker/sm75/runtime/w_int8,target=/w-int8 \
    --mount=type=bind,source=docker/sm75/patches/humming/sm75-wint8.patch,target=/sm75-wint8.patch \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /sm75-wint8.patch; \
    bash /w-int8/build.sh "$site"; \
    python3 -m compileall -q \
        "$site/vllm_sm75_wint8" \
        "$site/vllm/model_executor/layers/quantization/sm75_wint8.py" \
        "$site/vllm/model_executor/layers/quantization/humming.py" \
        "$site/vllm/model_executor/layers/quantization/__init__.py"; \
    python3 -c 'from vllm_sm75_wint8 import ops; assert ops.padded_k(65) == 128; from vllm.model_executor.layers.quantization.sm75_wint8 import Sm75Wint8Config, Sm75Wint8LinearMethod; from vllm.model_executor.layers.quantization.humming import HummingConfig; import vllm.model_executor.layers.quantization.humming'

# HummingLinearMethod swaps its class to UnquantizedLinearMethod when a
# checkpoint layer loads plain FP16/BF16 weights. The class swap bypasses
# __init__, so initialize the base GEMM implementation before
# process_weights_after_loading() dereferences self._gemm_impl.
RUN --mount=type=bind,source=docker/sm75/patches/humming/humming-unquantized-fallback-init.patch,target=/humming-unquantized-fallback-init.patch \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /humming-unquantized-fallback-init.patch; \
    python3 -m compileall -q "$site/vllm/model_executor/layers/quantization/humming.py"; \
    python3 -c 'from vllm.model_executor.layers.linear import UnquantizedLinearMethod; from vllm.model_executor.layers.quantization.humming import HummingLinearMethod, HummingConfig'

# FlashInfer FA2 packed query lengths 65..128 with 128-dim heads and 1-byte FP8
# KV select 64-row Q tiles instead of one 128-row tile. This targets the
# Muse-Glimmer DFlash2/7 target verification step (8 query tokens x GQA 16 =
# 128 packed rows) without changing other Q tile shapes. Adapted from
# lepoulet1/VLLM-SM75-lepoulet commit 7851c990bcb4c087ba85b056b4084b5dc32e12e7
# (Apache-2.0), 07-attn-glimmer.patch.
# The generated FA2 host sources include a versioned copy of the patched
# scheduler header, so existing FlashInfer JIT caches notice the changed source
# and rebuild the affected batch-prefill modules instead of reusing stale ones.
RUN --mount=type=bind,source=docker/sm75/patches/muse/flashinfer-fp8-verify-tile-q.patch,target=/flashinfer-tile-q.patch \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /flashinfer-tile-q.patch; \
    cp "$site/flashinfer/data/include/flashinfer/attention/scheduler.cuh" \
        "$site/flashinfer/data/include/flashinfer/attention/scheduler_muse_tileq_v1.cuh"; \
    grep -q 'MuseTileQ' "$site/flashinfer/data/include/flashinfer/attention/scheduler.cuh"; \
    grep -q 'scheduler_muse_tileq_v1.cuh' "$site/flashinfer/data/csrc/batch_prefill.cu"; \
    grep -q 'scheduler_muse_tileq_v1.cuh' "$site/flashinfer/data/csrc/batch_prefill_paged.cu"

# SWA next-turn KV retention, adapted from lepoulet1/VLLM-SM75-lepoulet
# (01-swa-next-turn.patch, Apache-2.0). Opt-in with
# VLLM_SWA_NEXT_TURN_RETENTION=1; off by default. Keep this layer last so
# existing runtime stages stay cached.
RUN --mount=type=bind,source=docker/sm75/patches/kv_cache/swa-next-turn-retention.patch,target=/swa-next-turn-retention.patch \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /swa-next-turn-retention.patch; \
    python3 -m compileall -q \
        "$site/vllm/envs.py" \
        "$site/vllm/v1/core/block_pool.py" \
        "$site/vllm/v1/core/kv_cache_coordinator.py" \
        "$site/vllm/v1/core/kv_cache_manager.py" \
        "$site/vllm/v1/core/single_type_kv_cache_manager.py"; \
    python3 -c 'import vllm.envs as envs; assert envs.VLLM_SWA_NEXT_TURN_RETENTION is False; from vllm.v1.core.block_pool import BlockPool; assert hasattr(BlockPool, "refresh_cached_blocks")'

# DFlash exact seq_lens prefetch for FlashInfer metadata (opt-in), plus the
# FP32 rejection-sampling residual fix backported from vllm-project/vllm#65176
# (head commit 4826cce2b7cca9937c9b4f89adf925b6545d2036). The kernel patch is
# applied verbatim from that PR; only the standalone regression test is adapted
# to this repository's tests/standalone_tests layout.
# VLLM_DFLASH_PREP_SEQ_LENS=0|1|2 defaults to 0 (off); mode 2 verifies the
# prefetched values against the original synchronous read.
# Adapted from lepoulet1/VLLM-SM75-lepoulet 7851c990bcb4c087ba85b056b4084b5dc32e12e7
# (docker/sm75/lepoulet/02-preparation-avancee.patch, Apache-2.0).
# 0003 plans single-request verification steps before their length is known.
# 0004 lets DFlash's non-causal draft queries use Triton split-K.
RUN --mount=type=bind,source=docker/sm75/patches/dflash,target=/dflash-patches \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /dflash-patches/0001-dflash-prep-seq-lens.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /dflash-patches/0002-rejection-sampling-residual-fp32.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /dflash-patches/0003-plan-ahead.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
        < /dflash-patches/0004-triton-split-k-non-causal.patch; \
    python3 -m compileall -q \
        "$site/vllm/envs.py" \
        "$site/vllm/v1/attention/backends/flashinfer.py" \
        "$site/vllm/v1/attention/ops/triton_unified_attention.py" \
        "$site/vllm/v1/worker/gpu/model_runner.py" \
        "$site/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py"; \
    python3 -c 'from vllm import envs; from vllm.v1.attention.backends.flashinfer import FlashInferBackend, DFLASH_PREP_SEQ_LENS; from vllm.v1.worker.gpu.model_runner import GPUModelRunner; from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as rsu; assert envs.VLLM_DFLASH_PREP_SEQ_LENS == 0; assert DFLASH_PREP_SEQ_LENS == 0; assert hasattr(rsu, "_compute_max_and_sumexp_excluding_max")'

# Muse W4A8 decode: q/k/v and the output gate read the same input and each fill
# about half of TU102, so compute them in one call.
RUN --mount=type=bind,source=docker/sm75/patches/muse/w4a8-merge-output-gate.patch,target=/w4a8-merge-output-gate.patch \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /w4a8-merge-output-gate.patch; \
    python3 -m compileall -q "$site/vllm/model_executor/models/muse_glimmer.py"

# Check the lengths of allowed_token_ids, logit_bias, stop token ids and
# bad_words in the API process. The worker raises for lists that are too long,
# which ends the engine for every client; see vllm-project/vllm#55164 and
# #73013. Python only, so the stages above stay cached.
RUN --mount=type=bind,source=docker/sm75/patches/sampling/sampler-list-limits.patch,target=/sampler-list-limits.patch \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /sampler-list-limits.patch; \
    python3 -m compileall -q \
        "$site/vllm/sampling_params.py" \
        "$site/vllm/v1/engine/input_processor.py"; \
    python3 -c 'from vllm import SamplingParams; from vllm.v1.engine.input_processor import InputProcessor; assert hasattr(SamplingParams, "verify_sampler_limits")'
