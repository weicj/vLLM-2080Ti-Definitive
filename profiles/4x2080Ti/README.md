# 4x2080Ti Profiles

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

Four RTX 2080 Ti (TU102, sm75) in one box. Every profile here runs TP4 and
therefore requires peer access across both NVLink islands — see the
[Qwen4 35B-A3B P2P note](qwen4-35b-a3b/README.md#p2p-is-required-for-every-profile-on-this-page).

- [Qwen4 35B-A3B](qwen4-35b-a3b/README.md)

## Shared notes

- **BAR1 P2P is a prerequisite, not a tuning step.** With NVIDIA 615.78.08 use
  `aikitoria/open-gpu-kernel-modules@615.78.08-p2p` kernel modules, stock
  userspace and GSP firmware, plus `iommu=pt` and `pcie_acs_override`. Set
  `NCCL_P2P_LEVEL=SYS`. Verify with `nvidia-smi topo -p2p r` (all pairs `OK`).
- **`VLLM_QWEN4_SM75_TUNING=1` needs the sm75 multicast guard** (see the linked
  Qwen4 note). Unpatched it segfaults the worker, or panics the display engine
  as `kern_disp_0400.c:236` when BAR1-P2P modules are loaded.
- `max_num_seqs=1` profiles use the QSA direct-DCP path and are much faster on
  long prompts; raising the cap for concurrency costs up to 83 % of 32K-prompt
  prefill. That is a scheduler-level trade in the patch, not a hardware limit.
- Clock the cards to the unlocked range (`-lgc 1500,2145`) and keep the memory
  VF offset; `tu10x` firmware unlock is worth 10–13 % prefill on its own.
  Pinning `-lgc 1500,1500` loses 12 % prefill / 11 % decode at 4K.
