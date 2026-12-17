# Qwen4 35B-A3B · 4x2080Ti

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../../README.zh-CN.md)

[NVFP4 权重](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [FP8 权重](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [DFlash2 草稿模型](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

## 本页所有配置都需要 P2P

这些配置在四张卡上运行 TP4。若 Turing 机器的 NVLink 桥仅覆盖 0↔3 与 1↔2，
TP4 会跨越两个 PCIe 岛，因此进程需要四张卡之间的 peer access：

- 启用 BAR1 P2P 的内核模块（615.78.08 对应
  `aikitoria/open-gpu-kernel-modules@615.78.08-p2p`，并设置 `iommu=pt`、
  `pcie_acs_override=downstream,multifunction`）。
- 每个配置的 `.env` 都设置了 `NCCL_P2P_LEVEL=SYS`；原版 NVML 仍报告不支持
  P2P，否则 NCCL 会退回 SHM（约 3.7 GB/s，而单条链路为约 25.8 GB/s）。
- `nvidia-smi topo -p2p r` 必须对所有组合显示 `OK`。

没有 peer access 时引擎根本无法启动：
`CUDART error: peer access is not supported between these two devices`。
这与模型和调优设置无关。若机器无法启用 P2P，请改用
[2x2080Ti](../../2x2080Ti/qwen4-35b-a3b/README.zh-CN.md) 配置——它们位于单个
NVLink 桥内，无需 P2P。

## 配置

| 配置 | 权重 | KV | 上下文 | 投机解码 | 并发 | 消息类型 |
|---|---:|---|---:|---|---:|---|
| [nvfp4/dflash2-fp8kv-1x524K-text-image.env](nvfp4/dflash2-fp8kv-1x524K-text-image.env) | NVFP4 | FP8 | 1 x 524K | DFlash2/7 | 1 | text+image |
| [nvfp4/dflash2-fp8kv-1x1M-text-image.env](nvfp4/dflash2-fp8kv-1x1M-text-image.env) | NVFP4 | FP8 | 1 x 1M | DFlash2/7 | 1 | text+image |
| [nvfp4/dflash2-fp8kv-2x950K-text-image.env](nvfp4/dflash2-fp8kv-2x950K-text-image.env) | NVFP4 | FP8 | 2 x 950K | DFlash2/7 | 2 | text+image |
| [nvfp4/dflash2-fp8kv-3x650K-text-image.env](nvfp4/dflash2-fp8kv-3x650K-text-image.env) | NVFP4 | FP8 | 3 x 650K | DFlash2/7 | 3 | text+image |
| [nvfp4/dflash2-fp8kv-4x490K-text-image.env](nvfp4/dflash2-fp8kv-4x490K-text-image.env) | NVFP4 | FP8 | 4 x 490K | DFlash2/7 | 4 | text+image |
| [fp8/dflash2-fp8kv-1x524K-text-image.env](fp8/dflash2-fp8kv-1x524K-text-image.env) | FP8 | FP8 | 1 x 524K | DFlash2/7 | 1 | text+image |
| [fp8/dflash2-fp8kv-1x1M-text-image.env](fp8/dflash2-fp8kv-1x1M-text-image.env) | FP8 | FP8 | 1 x 1M | DFlash2/7 | 1 | text+image |
| [fp8/dflash2-fp8kv-2x700K-text-image.env](fp8/dflash2-fp8kv-2x700K-text-image.env) | FP8 | FP8 | 2 x 700K | DFlash2/7 | 2 | text+image |
| [fp8/dflash2-fp8kv-3x470K-text-image.env](fp8/dflash2-fp8kv-3x470K-text-image.env) | FP8 | FP8 | 3 x 470K | DFlash2/7 | 3 | text+image |
| [fp8/dflash2-fp8kv-4x350K-text-image.env](fp8/dflash2-fp8kv-4x350K-text-image.env) | FP8 | FP8 | 4 x 350K | DFlash2/7 | 4 | text+image |

目录按权重精度归档，文件名标明 KV 缓存精度。

| 目录 | 权重 | KV 缓存 | DCP | 说明 |
|---|---|---|---|---|
| `fp8/` | FP8 | FP8 | 2 | 参考权重 |
| `nvfp4/` | NVFP4 | FP8 | 2 | 权重更小，多约 1M KV token |

本页所有配置均使用 FP8 KV 与 DCP2；NVFP4 KV 仅作为双卡 TP2 选项
（见 [2x2080Ti 指南](../../2x2080Ti/qwen4-35b-a3b/README.zh-CN.md)）。

## 启动 KV 余量

在 v0.3.5-post8 Docker 镜像上实测：4× RTX 2080 Ti 22 GB，驱动 620.85.02，
BAR1-P2P 内核模块，SM 频率锁定 1500 MHz，TP4 × PP1（DCP2）。“所需”为
`MAX_MODEL_LEN × MAX_NUM_SEQS`；每卡空闲显存为启动与 smoke 请求之后、基准测试
之前的范围。

| 配置 | 所需 KV token | 启动 GPU KV token | 池 / 所需 | 该上下文的 KV 容量 | 每卡空闲显存 |
|---|---:|---:|---:|---:|---:|
| fp8 1x1M | 1,048,576 | 2,243,077 | 2.14× | 2.14× | 2,458–2,504 MiB |
| fp8 1x524K | 524,288 | 2,051,395 | 3.91× | 3.91× | 2,458–2,504 MiB |
| fp8 2x700K | 1,400,000 | 2,125,925 | 1.52× | 3.04× | 2,492–2,538 MiB |
| fp8 3x470K | 1,410,000 | 1,999,840 | 1.42× | 4.25× | 2,488–2,512 MiB |
| fp8 4x350K | 1,400,000 | 1,808,040 | 1.29× | 5.17× | 2,492–2,538 MiB |
| nvfp4 1x1M | 1,048,576 | 3,216,605 | 3.07× | 3.07× | 2,474–2,526 MiB |
| nvfp4 1x524K | 524,288 | 2,955,077 | 5.64× | 5.64× | 2,472–2,500 MiB |
| nvfp4 2x950K | 1,900,000 | 3,176,304 | 1.67× | 3.34× | 2,488–2,540 MiB |
| nvfp4 3x650K | 1,950,000 | 3,019,545 | 1.55× | 4.65× | 2,488–2,540 MiB |
| nvfp4 4x490K | 1,960,000 | 2,826,923 | 1.44× | 5.77× | 2,490–2,522 MiB |

## 1M 上下文在 4K 下 prefill 慢约 27 %

相同 NVFP4 权重、FP8 KV、DCP2、单路、锁定 1500 MHz；两次独立启动：

| `MAX_MODEL_LEN` | 启动 GPU KV token | 4K/128 | 32K/512 |
|---|---:|---|---|
| 524,288 | 2,955,077 | 9,502 / 462 | 7,978 / 452 |
| 1,048,576 | 3,216,605 | 6,923 / 441 | 6,168 / 430 |

除非确实需要 1M 上下文，否则优先选择 524K 配置：`1x1M` 在吞吐上并不是
`1x524K` 的超集。

## 实测

4x RTX 2080 Ti 22 GB，驱动 620.85.02，BAR1-P2P 内核模块，SM 频率锁定
1500 MHz（nvidia-pstate 空闲 P8、负载 P2），显存利用率 0.96，v0.3.5-post8
Docker 镜像（vLLM 0.34.0），DFlash2 k=7，温度 0。提示长度 4K / 10K / 32K，
生成 128 / 400 / 512 token；每个配置的基准使用唯一提示前缀，并发 1 为两次
预热加三次测量，多路为一次预热加两次测量。数值为中位数 prefill / decode
token/s；并发大于 1 时为聚合值。

| 配置 | 4K/128 | 10K/400 | 32K/512 |
|---|---|---|---|
| nvfp4 1x524K | 9,502 / 462 | 8,211 / 460 | 7,978 / 452 |
| nvfp4 1x1M | 6,923 / 441 | 6,254 / 441 | 6,168 / 430 |
| nvfp4 2x950K | 3,907 / 827 | 4,377 / 766 | 4,676 / 727 |
| nvfp4 3x650K | 5,438 / 992 | 5,453 / 904 | 5,433 / 850 |
| nvfp4 4x490K | 5,937 / 983 | 5,831 / 869 | 5,825 / 813 |
| fp8 1x524K | 6,886 / 431 | 6,233 / 430 | 6,148 / 420 |
| fp8 1x1M | 6,865 / 435 | 6,215 / 434 | 6,144 / 422 |
| fp8 2x700K | 4,100 / 810 | 4,348 / 755 | 4,604 / 714 |
| fp8 3x470K | 6,185 / 1,021 | 6,634 / 929 | 6,602 / 870 |
| fp8 4x350K | 6,063 / 982 | 5,802 / 869 | 5,811 / 809 |

所有配置均以 launcher `--mode fast` 运行，该模式启用
`VLLM_QWEN4_SM75_TUNING=1`；v0.3.5-post8 镜像已包含 sm75 multicast 保护
（PR #300）。未包含该保护的旧版本会在每张 2080 Ti 上使 worker 崩溃，并在
加载 BAR1-P2P 内核模块时拖垮显示引擎
（`NVRM: nvAssertFailedNoLog: Assertion failed: value == 1 @ kern_disp_0400.c:236`）。
