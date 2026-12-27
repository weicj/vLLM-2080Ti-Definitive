# 非交互启动

默认镜像使用 `./build.sh` 构建，NemoChonk 使用 `./build.sh --with-nemochonk`。传入相对 `profiles/` 的配置路径。用 `--print-config` 检查当前镜像与上游版本。

```bash
./launcher.sh \
  --model-dir /path/to/Qwen3.8-27B-INT4 \
  --profile qwen38-27b/int4_w4a16/2x16G/tp2/mtp3-fp8kv-1x262K-text-only.env \
  --mode fast \
  --gpu-devices 0,1 \
  --tp-size 2 \
  --pp-size 1 \
  --print-config
```

`--mode` 可省略，默认是 `fast`。没有 `MODE` 的 profile 会保留 launcher 的选择；profile 中显式的 `MODE=normal` 或 `MODE=fast` 可以覆盖它。目录中不再区分 `fast/` 和 `normal/`。

可以使用 `--model-dir`、`--speculative-model`、`--profile`、`--mode`、`--gpu-devices`、`--dp-size`、`--tp-size`、`--pp-size`、`--port`、`--start-timeout` 和 `--print-config`。高级 launcher/runtime 参数使用 `--set KEY=VALUE`。不要把 Prefix Cache、Mamba cache、GPU、DP_SIZE、端口或模型路径写入 profile，验证器会拒绝这些字段。

`--dp-size` 默认为 `1`；大于 `1` 时会以 `--data-parallel-size` 传给 vLLM。Launcher 要求 `DP_SIZE × TP_SIZE × PP_SIZE` 等于所选 GPU 数量。例如四卡使用 `--dp-size 2` 时，只能配合 `--tp-size 2 --pp-size 1` 或 `--tp-size 1 --pp-size 2`。部分 profile 有额外的布局限制，例如 Muse 和 Qwen4 TP2×PP2 要求 DP1。

Prefix Cache 是 Launcher 的全局设置，默认开启。使用 `--set DISABLE_PREFIX_CACHING=1` 可全局关闭。必须关闭 Prefix Cache 才能运行的路线放在 **Experimental profiles** 菜单中。

Profile 库是验证矩阵，不代表每个文件在每台机器上都能运行。只有外部审计完成启动、4K/128、32K/512、并发和图文正确性验证后，路线才会被 promote。

选择 `--service-scope lan`（local + LAN）即可向局域网浏览器提供服务。LAN 模式默认允许跨域请求和 Private Network Access 预检。在 **Advanced options** 中，API allowed origins 留空会使用服务范围的默认值，也可以填入允许的来源 JSON 数组，或填 `[]` 禁止跨域访问。比如只允许 LLM Speed Chat 时，可使用 `--api-allowed-origins '["https://weicj.github.io"]'`。每个来源填写协议、主机和可选端口，省略 URL 路径。Local-only 模式默认使用 `[]`。浏览器提示访问本地网络时，请允许该网页访问。


## Prefill 调度

在 **Edit current runtime parameters → Advanced options → Prefill scheduling** 中可以设置这两个值。
Launcher 默认在有其他请求竞争时限制每条请求单步 prefill 最多 128 tokens，
并在有 decode 时每 4 个调度步允许一次 prefill。只有一个请求且队列为空时，
仍可使用完整批预算。Profile 显式填写的 prefill 上限优先于 launcher 默认值，
命令行和环境变量可以跨模型覆盖 profile 设置。

直接指定可用 `--long-prefill-token-threshold 128 --prefill-schedule-interval 4`。
上限设为 `0` 关闭限制，间隔设为 `1` 允许每步 prefill。调大间隔会给正在解码的
请求留出更多调度步，新请求的首字延迟也会增加。请求积压时，调度器可以放宽间隔。

## Qwen4 循环模式

选择 Qwen4-35B-A3B 循环 Profile，在 Launcher 的 **Edit current runtime
parameters → Looped Qwen4** 中设置 `ckpt_best_alesha_v3.safetensors` 的路径，
也可以用 `--qwen4-loop-adapter FILE` 设置。用 `--qwen4-loop 1` 或
`--qwen4-loop 0` 覆盖 Profile 的开关。给已有 Profile 开启循环时，参照同权重的
循环档设置上下文和并发。 [下载 v3 适配器](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/blob/main/v1_step40/ckpt_best_alesha_v3.safetensors) · [Jason Titus 的 LoopedQwen](https://github.com/jasontitus/loopedqwen)

```bash
./launcher.sh \
  --profile qwen4-35b-a3b/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-1x500K-text-image-loop.env \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --speculative-model /path/to/Qwen4-35B-A3B-Dflash2 \
  --qwen4-loop-adapter /path/to/ckpt_best_alesha_v3.safetensors \
  --gpu-devices 0,1,2,3 --tp-size 4 --pp-size 1 \
  --print-config
```

## Qwen Flash Next 的 PLE 放置

`--ple-placement ssd` 为默认值，从权重文件按需读取 PLE 行，Linux 页缓存命中时会从缓存返回。
`--ple-placement ram` 会把 PLE 表载入锁页主存。也可通过环境变量 `PLE_PLACEMENT`
设置为 `ssd` 或 `ram`，用 `--print-config` 核对生效的选项。

## Flash Next GGUF 实验性主存配置

Launcher 运行参数菜单和 CLI 提供四个选项，默认均为 0。

| 选项 | 放置方式 |
| --- | --- |
| `--gguf-qsa-cpu-gib` | 每卡活跃 QSA K/V 的锁页主存上限。设为正数将 QSA K/V 池放入主存。索引页、循环状态和草稿 KV 留在显存。 |
| `--gguf-qsa-gpu-mib` | 当 QSA 主存预算大于 0 时，从固定 KV 显存预算中预留指定 MiB 给 QSA。优先分配空闲显存块，用完后分配主存块。预留值必须为偶数。 |
| `--gguf-expert-cpu-gib` | 每卡路由专家的锁页主存上限。按整组量化专家投影放置，单 token 解码时将选中的权重搬到显存。 |
| `--gguf-expert-cache-slots` | 每组主存专家投影的显存缓存槽数。单 token 解码时将重复路由到的专家放入显存缓存，冷读从主存取权重。 |

部分回落只把活跃 QSA K/V 放到主存，设置正数的 `--gguf-qsa-cpu-gib` 即可。再设置
正数的 `--gguf-qsa-gpu-mib` 可启用显存优先溢出。两项都设为 0 时，全部 KV 留在显存。

QSA 溢出模式在启动时映射两段内存。活跃块释放前地址固定，调度器优先重用空闲显存块。显存预留计入
`--kv-cache-mib`，该模式要求 CUDA 支持主机 NUMA 虚拟内存。每卡单独分配主存。启动前可用
`--print-config` 检查各预算。

## 实验性 SSD 前缀缓存

Launcher 可以启用 vLLM 内置的 `OffloadingConnector`，通过 CPU 暂存层和文件系统层将已完成的前缀 KV 块写入磁盘，不需要常驻的独立缓存进程。目录必须位于持久化存储上；重启后保持模型路径、KV 精度、块布局和并行配置一致。CPU 暂存空间占用主机内存，不会增加 GPU KV 容量。每次启动前，launcher 会读取目标模型和本地草稿模型的全部文件，按内容摘要选择独立的磁盘命名空间。因此在原路径替换权重后不会读到旧 KV；代价是启动时额外完整读取一次检查点。旧命名空间需要手动清理以回收空间。切换到不兼容的运行时仍需清理缓存。磁盘缓存要求检查点位于本地目录；launcher 启动和服务运行期间不要修改检查点文件。

文件系统层不会自动淘汰旧文件，也没有磁盘配额；请使用空间充足的专用卷，监控用量，并在服务停止后清理过期缓存。`KV_DISK_CPU_BYTES` 只限制主机内存暂存空间。启用磁盘缓存时 launcher 固定 `PYTHONHASHSEED=0`，并拒绝其他值，以保证重启后的块哈希稳定。

在 vLLM 0.34.0 上，Muse-Glimmer 图文路线不能使用磁盘 KV 缓存。Launcher 使用 `kv_role: kv_both` 的 `OffloadingConnector` 会让 vLLM 把已禁用（`limit=0`）的 `video` 模态当作只接收 embedding 的模态，将编码器预算从 4,096 提高到 76,800 tokens，导致启动时的编码器 profiling OOM。Launcher 会拒绝该组合；在上游 vLLM 修复前请关闭磁盘 KV，或改用纯文本路线。参见 [issue #324](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/324) 与 [vllm-project/vllm#76843](https://github.com/vllm-project/vllm/issues/76843)。

```bash
./launcher.sh \
  --model-dir /path/to/Qwen3.8-27B-AWQ-INT4 \
  --gpu-devices 0,1,2,3 --tp-size 4 \
  --set KV_DISK_CACHE_DIR=/path/to/ssd-cache \
  --set KV_DISK_CPU_BYTES=4294967296 \
  --print-config
```

去掉 `--print-config` 即可启动。启用后 launcher 会要求打开前缀缓存，并设置稳定的 `PYTHONHASHSEED`。停止服务前应等待 `vllm:kv_offload_tiering_active_cascade_jobs` 回到零。重启后可查看 `vllm:external_prefix_cache_hits_total`，以及文件系统层的 `vllm:kv_offload_tiering_chunk_hits_total`、`vllm:kv_offload_tiering_read_bytes_total`。
