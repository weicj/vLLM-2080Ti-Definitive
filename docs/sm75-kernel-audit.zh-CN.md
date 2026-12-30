# SM75 内核资源审计

`tools/sm75_kernel_audit.py` 通过 `cuobjdump --dump-resource-usage` 检查编译后的
CUDA 产物，在出现非预期目标架构或资源超限时返回失败。工具只读、不需要 GPU，
可接受共享库、cubin/fatbin，或包含 `.so`/`.cubin`/`.fatbin` 的目录。

```bash
python3 tools/sm75_kernel_audit.py \
  /usr/local/lib/python3.12/dist-packages/vllm_sm75_muse/libw4a8.so
```

默认门禁只允许 `sm_75` 内核，并要求 `LOCAL=0`、`STACK=0`、
`SHARED <= 65536` 字节。可用 `--allow-arch`、`--max-local`、`--max-stack`、
`--max-smem` 或 `--max-regs` 针对特定产物集调整预算。`--format json` 输出
机器可读报告，包含每个内核的寄存器/共享内存/本地内存/栈用量及聚合违规项。

在已构建的运行时镜像中，可以只读方式检查已安装的 SM75 扩展：

```bash
docker run --rm --entrypoint python3 \
  -v "$PWD:/repo:ro" -w /repo \
  vllm-2080ti:0.3.8-vllm0.34.0 \
  tools/sm75_kernel_audit.py --format json \
  /usr/local/lib/python3.12/dist-packages/vllm_sm75_muse/
```

所有产物通过时退出码为 `0`；发现架构或资源违规时为 `1`；`cuobjdump` 或输入
路径无效时为 `2`。
