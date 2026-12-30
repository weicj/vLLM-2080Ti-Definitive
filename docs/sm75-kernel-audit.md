# SM75 Kernel Audit

`tools/sm75_kernel_audit.py` inspects compiled CUDA artifacts with
`cuobjdump --dump-resource-usage` and fails on unexpected target
architectures or resource-budget violations. It is read-only, needs no GPU,
and works on shared libraries, cubins/fatbins, or directories containing
`.so`/`.cubin`/`.fatbin` files.

```bash
python3 tools/sm75_kernel_audit.py \
  /usr/local/lib/python3.12/dist-packages/vllm_sm75_muse/libw4a8.so
```

The default gate allows only `sm_75` kernels with `LOCAL=0`, `STACK=0`, and
`SHARED <= 65536` bytes. Use `--allow-arch`, `--max-local`, `--max-stack`,
`--max-smem`, or `--max-regs` to adjust the budgets for a specific artifact
set. `--format json` produces a machine-readable report with per-kernel
register/shared/local/stack values and aggregated violations.

Inside a built runtime image, run the tool read-only against installed SM75
extensions:

```bash
docker run --rm --entrypoint python3 \
  -v "$PWD:/repo:ro" -w /repo \
  vllm-2080ti:0.3.8-vllm0.34.0 \
  tools/sm75_kernel_audit.py --format json \
  /usr/local/lib/python3.12/dist-packages/vllm_sm75_muse/
```

Exit status is `0` when all artifacts pass, `1` when any architecture or
resource violation is found, and `2` when `cuobjdump` or the input paths are
invalid.
