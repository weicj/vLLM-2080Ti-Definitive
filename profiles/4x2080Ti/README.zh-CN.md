# 4x2080Ti 配置

Language: [English](README.md) | 简体中文

[返回配置指南](../README.md)

四张 RTX 2080 Ti（TU102，sm75）同机。本页所有配置均使用 TP4，因此必须跨两个
NVLink 岛具备 peer access —— 参见
[Qwen4 35B-A3B 的 P2P 说明](qwen4-35b-a3b/README.md#p2p-is-required-for-every-profile-on-this-page)。

- [Qwen4 35B-A3B](qwen4-35b-a3b/README.md)

## 通用说明

- **BAR1 P2P 是前提条件，不是调优步骤。** NVIDIA 615.78.08 需使用
  `aikitoria/open-gpu-kernel-modules@615.78.08-p2p` 内核模块、原版用户态与 GSP
  固件，并设置 `iommu=pt`、`pcie_acs_override`，以及 `NCCL_P2P_LEVEL=SYS`。
  用 `nvidia-smi topo -p2p r` 验证（所有组合应为 `OK`）。
- **`VLLM_QWEN4_SM75_TUNING=1` 需要 sm75 multicast 保护补丁**。未打补丁时
  worker 会段错误，或在内核模块启用 BAR1-P2P 时触发
  `kern_disp_0400.c:236` 显示引擎断言并重载驱动。
- `max_num_seqs=1` 的配置走 QSA 直连 DCP 路径，长提示明显更快；提高并发上限
  最多会损失 83 % 的 32K 提示 prefill。这是补丁中的调度取舍，不是硬件限制。
- 建议使用解锁后的加速区间（`-lgc 1500,2145`）并保留显存 VF 偏移；`tu10x`
  固件解锁本身可带来 10–13 % prefill。固定 `-lgc 1500,1500` 在 4K 下损失
  12 % prefill / 11 % decode。
