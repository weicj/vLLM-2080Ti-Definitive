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

`--mode` 可省略，默认是 `fast`。没有 `MODE` 的 profile 会保留 launcher 的选择；profile 中显式的 `MODE=normal` 或 `MODE=fast` 可以覆盖它。`--mode` 预设与 Muse 质量档位目录（`profiles/muse15-30b/{quality,normal,fast,aggressive}/`）是两套独立概念。

可以使用 `--model-dir`、`--speculative-model`、`--profile`、`--mode`、`--gpu-devices`、`--dp-size`、`--tp-size`、`--pp-size`、`--port`、`--start-timeout` 和 `--print-config`。高级 launcher/runtime 参数使用 `--set KEY=VALUE`。不要把 Prefix Cache、Mamba cache、GPU、DP_SIZE、端口或模型路径写入 profile，验证器会拒绝这些字段。

配置解析完成后，可用 `--preflight` 在启动 Docker 或加载模型前执行只读主机检查：
模型与草稿目录、profile 文件、日志/状态/运行时路径可写性、TCP 端口占用、
运行时镜像是否存在、所选 GPU 是否可见/是否为 SM75/显存状态，以及磁盘 KV
缓存目录与 checkpoint 指纹。任一检查失败时返回状态码 `1`。`--preflight-json`
以单个 JSON 对象输出同一份报告，便于脚本和 CI 使用；警告会记录但不导致失败。

```bash
./launcher.sh \
  --model-dir /path/to/Qwen3.8-27B-INT4 \
  --profile qwen38-27b/int4_w4a16/2x16G/tp2/mtp3-fp8kv-1x262K-text-only.env \
  --gpu-devices 0,1 --tp-size 2 --pp-size 1 \
  --port 8000 --preflight
```

`--dp-size` 默认为 `1`；大于 `1` 时会以 `--data-parallel-size` 传给 vLLM。Launcher 要求 `DP_SIZE × TP_SIZE × PP_SIZE` 等于所选 GPU 数量。例如四卡使用 `--dp-size 2` 时，只能配合 `--tp-size 2 --pp-size 1` 或 `--tp-size 1 --pp-size 2`。部分 profile 有额外的布局限制，例如 Muse 和 Qwen4 TP2×PP2 要求 DP1。

Prefix Cache 是 Launcher 的全局设置，默认开启。使用 `--set DISABLE_PREFIX_CACHING=1` 可全局关闭。必须关闭 Prefix Cache 才能运行的路线放在 **Experimental profiles** 菜单中。

Profile 库是验证矩阵，不代表每个文件在每台机器上都能运行。只有外部审计完成启动、4K/128、32K/512、并发和图文正确性验证后，路线才会被 promote。

选择 `--service-scope lan`（local + LAN）即可向局域网浏览器提供服务。LAN 模式默认允许跨域请求和 Private Network Access 预检。在 **Advanced options** 中，API allowed origins 留空会使用服务范围的默认值，也可以填入允许的来源 JSON 数组，或填 `[]` 禁止跨域访问。比如只允许 LLM Speed Chat 时，可使用 `--api-allowed-origins '["https://weicj.github.io"]'`。每个来源填写协议、主机和可选端口，省略 URL 路径。Local-only 模式默认使用 `[]`。浏览器提示访问本地网络时，请允许该网页访问。

## 实例预设

`profiles/` 下的路线 Profile 随仓库发布，只包含路线字段。**实例预设**是用户自有的完整服务配置快照，包含模型与草稿路径、对外模型名、端口/范围/CORS 端点、GPU 拓扑、路线/Profile 字段，以及全局对话/工具/思考/前缀缓存默认设置。预设默认保存在仓库之外的 `${XDG_CONFIG_HOME:-~/.config}/vllm-2080ti/instance-presets`，不随仓库发布也不会被提交；可通过 `LAUNCHER_INSTANCE_PRESET_DIR` 改到其他目录。

```bash
# 保存已解析的完整配置（模型路径、端点、GPU、Profile、对话默认设置）
./launcher.sh \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-INT4 \
  --profile muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x500K-text-image.env \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-INT4-assistant \
  --served-name muse-500k --port 8000 --service-scope lan \
  --gpu-devices 0,1 --mode fast \
  --save-instance-preset muse-2x500k

# 一条命令切换/启动已保存的预设（CLI/环境变量仍优先于预设值）
./launcher.sh --instance-preset muse-2x500k
./launcher.sh --instance-preset muse-2x500k --port 8010 --print-config

# 列出、导出、以新名称导入、删除预设
./launcher.sh --list-instance-presets
./launcher.sh --export-instance-preset muse-2x650k /path/to/muse-2x650k.json
./launcher.sh --import-instance-preset /path/to/muse-2x650k.json \
  --instance-preset-name muse-copy
./launcher.sh --delete-instance-preset muse-copy
```

优先级为 CLI > 环境变量 > 实例预设 > Profile/默认值。预设自带完整字段：如果它引用的路线 Profile 在当前 `PROFILE_DIR` 中不存在，launcher 会给出警告并继续使用预设保存的字段值。预设文件为 JSON（`vllm-2080ti.instance-preset/v1`），解析时不会执行 shell 代码；也可以用 `--import-instance-preset` 导入旧版 shell `start-manager.state` 快照。机器本地的 launcher 路径（`LOG_DIR`、`STATE_FILE`、`RUNTIME_ROOT`、`PROFILE_DIR`、`TEMPLATE_DIR`）和 shell 控制变量不会写入预设。`--save-instance-preset` 保存后立即退出，不会启动服务。

## Prefill 调度

在 **Edit current runtime parameters → Advanced options → Prefill scheduling** 中可以设置这两个值。
Launcher 默认在有其他请求竞争时限制每条请求单步 prefill 最多 128 tokens，
并在有 decode 时每 4 个调度步允许一次 prefill。只有一个请求且队列为空时，
仍可使用完整批预算。Profile 显式填写的 prefill 上限优先于 launcher 默认值，
命令行和环境变量可以跨模型覆盖 profile 设置。

直接指定可用 `--long-prefill-token-threshold 128 --prefill-schedule-interval 4`。
上限设为 `0` 关闭限制，间隔设为 `1` 允许每步 prefill。调大间隔会给正在解码的
请求留出更多调度步，新请求的首字延迟也会增加。请求积压时，调度器可以放宽间隔。

## KV 缓存超售

默认情况下，launcher 要求启动时的 KV 池能容纳配置的最坏情况――
`MAX_NUM_SEQS × MAX_MODEL_LEN` 个 token；vLLM 也会在准入请求前预留完整输入
序列长度（`--scheduler-reserve-full-isl`，在 vLLM 0.34.0 中默认开启）。这样可以
避免长 prompt 排在一个永远无法容纳其满上下文的 KV 池后面。

开启 `--allow-kv-oversubscription`（或 `ALLOW_KV_OVERSUBSCRIPTION=1`，或
`--set ALLOW_KV_OVERSUBSCRIPTION=1`；经典菜单的 Advanced options 和 Launcher
console 的 Service 设置也提供同一开关）后，只会跳过 launcher 的最坏情况多路
并发准入失败，并向 vLLM 传入 `--no-scheduler-reserve-full-isl`。启动 KV 池仍
必须至少容纳一次完整的 `MAX_MODEL_LEN` 上下文；超售不会允许 KV 池小于单请求
配置的上下文。vLLM 随后按当前 KV 余量准入请求，而不是预扣每条请求的完整
上下文。例如，2M token 的 KV 池可以在 `MAX_NUM_SEQS=8`、`MAX_MODEL_LEN=1048576`
下运行，只要并发请求当前的 KV 总和不超过容量；超出容量的请求会排队，并可能被
抢占后重新计算，因此准入不保证请求一定完成。

这不是容量提升，只改变准入策略。仍需为 prefill 激活留出余量，并在目标负载下
检查实时 KV 总和。该开关默认关闭。

## SM75 与主线 GPU 兼容模式

所选显卡全部为 SM75 时，launcher 保持原生 SM75 运行时和设置。非 SM75、SM75 与
非 SM75 混用、低于 SM75 或计算能力未知的选择会自动回退到 vLLM 主线兼容模式，
仍使用同一仓库镜像：SM75 专用设置保留但不会生效，KV 精度解析为 `auto`，启动
警告会列出被忽略的字段。DeepSeek V4.1 GGUF、NemoChonk、Qwen Flash-Next、
Looped Qwen4 等依赖 SM75 的路线会提前报错。`--force-sm75-features` 或
`FORCE_SM75_FEATURES=1`（也可通过控制台确认开关开启）可在非 SM75 显卡上强制
使用 SM75 特性，风险自担；launcher 的底层硬校验仍然生效。

## SM75 通用 W8A8 线性层路径

`VLLM_SM75_WINT8_LINEAR=auto`（默认）让随仓库发布的 W8 路线继续使用 Humming；
`force` 选择通用 SM75 W8A8 内核，`off` 关闭该路径。`--quantization sm75_wint8`
覆写会显式选择同一路径。仓库内 Muse INT8 `-wint8` Profile 设置
`VLLM_SM75_WINT8_LINEAR=force`。W8A8 相对 Humming 默认路径是有损的，因此这些
Profile 变体为显式 opt-in。

## SM75 FlashInfer PCIe 归约

在 SM75 多卡路线上，自定义 all-reduce 默认启用；当满足以下全部条件时，launcher
会自动选择 FlashInfer 的 PCIe IPC all-reduce：`TP_SIZE > 1`、未设置
`NCCL_P2P_DISABLE=1`、未关闭自定义 all-reduce（`CUSTOM_ALL_REDUCE_MODE=off` 或
`DISABLE_CUSTOM_ALL_REDUCE=1`）、所选 GPU 的计算能力均为 7.5、GPU rank 顺序检查
通过，且未显式设置 `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC`。该策略与模型族无关，
适用于 Qwen4、Qwen3.5/3.8、Muse、DeepSeek 及其他 SM75 路线；TP1 × 纯 PP 布局保持
不变。

显式设置 `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0` 或 `1` 始终优先。启动时
launcher 仍会检查所有 TP 对以及相邻 PP 对的 P2P 访问；检查失败会回落到 NCCL
共享内存传输，强制设置 `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0`，并添加
`--disable-custom-all-reduce`。`--print-config` 的 `Custom all-reduce` 字段会显示
最终选择。Qwen3.8 2x220K 前缀缓存路线有意保留 NCCL，不自动启用。

## FlashInfer 投机解码 seq_lens 预取

SM75 镜像包含一个可选的 FlashInfer 元数据预取补丁，移植自
[lepoulet1/VLLM-SM75-lepoulet](https://github.com/lepoulet1/VLLM-SM75-lepoulet)
（Apache-2.0，commit `7851c990bcb4c087ba85b056b4084b5dc32e12e7`，
`docker/sm75/patches/dflash/0001-dflash-prep-seq-lens.patch`）。它适用于所有目标
模型使用 FlashInfer 注意力后端的投机解码路线，不限于 Muse DFlash2。
`VLLM_DFLASH_PREP_SEQ_LENS=0|1|2` 默认 `0`（关闭）：模式 `1` 复用侧流提前复制到
主机的精确 `seq_lens`；模式 `2` 每次复用都会与原始同步读取结果校验，不一致时报错。
新请求、完成或抢占请求、prefill 批次、流水线/数据并行、PCP 与自适应验证仍走
原始同步路径。

模式 `1` 和 `2` 在仅有一个请求解码时还会提前规划：为下一步可能出现的每种 KV 页数
预先准备 FlashInfer 调度，由 GPU 选择正确的一份，CPU 无需等待当前步骤结束
（`docker/sm75/patches/dflash/0003-plan-ahead.patch`）。模式 `2` 会把每次选中的调度
与按真实长度生成的调度进行比对。该功能适用于启用 CUDA graph 的 FlashInfer `fa2`
验证步骤，且草稿 token 数不超过一个 KV 页；其他步骤仍按原方式读取精确长度。

使用 `--vllm-dflash-prep-seq-lens 1` 开启（或 `--set VLLM_DFLASH_PREP_SEQ_LENS=2`
启用逐次校验）。launcher 会拒绝 `0`/`1`/`2` 以外的值，并把导出的变量传入容器。
`--print-config` 在 `FlashInfer spec prefetch` 一行显示当前值。提前规划仅适用于
默认 SM75 镜像；NemoChonk 镜像（`--with-nemochonk`）不应用 DFlash 补丁，不支持
该选项。

## Muse Profile 分级

Muse Profile 先按档位、再按量化类型放在
`profiles/muse15-30b/{quality,normal,fast,aggressive}/<量化类型>/` 下：

- `quality/`：所有 Muse 量化的三个调优开关全关基线参考，包括 INT4 W4A8
  （含 2×400K、FP8 KV 参考档）、NVFP4 W4A16、INT8 W8A8 与 FP8 W8A16。NVFP4、
  INT8、FP8 目前只随仓提供该档；如需其他档位，用户可通过 `--set`/环境变量或
  所需档位下的本地 Profile 自行开启开关。
- `normal/`：0.3.11 默认档，只开启 DFlash 提前规划
  （`VLLM_DFLASH_PREP_SEQ_LENS=1`），保住既有上下文预算，输出逐字节一致，
  解码吞吐提升约 11%～14%。提前规划缓冲在运行时按活跃 wrapper 懒分配，约
  2 MiB GPU + 2 MiB pinned host。目前仅随仓提供 INT4 W4A8 档。
- `fast/`：开启 W4A8 输出门控合并
  （`VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE=1`）和提前规划，关闭 split-K；约增加
  0.50 GiB/GPU，使用较小的 2×350K 上下文预算，输出逐字节一致，解码吞吐提升
  约 17%～20%。目前仅随仓提供 INT4 W4A8 档。
- `aggressive/`：三个开关全开，包含 Triton 非因果 split-K
  （`VLLM_TRITON_NONCAUSAL_SPLITK=1`）。split-K 可能改变低位 FP16 舍入，并在
  部分开放题上改变贪心轨迹；该档作为最高解码速度的显式选项。目前仅随仓提供
  INT4 W4A8 档（2×350K 与 3×220K）。

Launcher 允许在 route Profile 中直接设置这些字段，也可通过 `--set KEY=VALUE` 或
环境变量设置；会校验 `0`/`1`（`VLLM_DFLASH_PREP_SEQ_LENS` 校验 `0`/`1`/`2`）并
转发到容器。`--print-config` 会显示合并门控和 split-K 当前值。环境变量默认均为
`0`，随仓发布的 `normal/`、`fast/`、`aggressive/` 各档显式设置对应开关，
`quality/` 则使用这些默认值。三个开关都需要带对应补丁的 SM75 运行时镜像；
未包含补丁时这些变量会被忽略。

## 重复惩罚

Launcher 默认关闭重复惩罚，不设置时不改变模型自身的生成默认值。该选项是
Launcher 全局设置，不是路线 Profile 字段，适用于所有模型家族：

- `--repetition-penalty`（不带值）或 `REPETITION_PENALTY=1` 会启用 Launcher
  默认值 `1.05`。
- `--repetition-penalty 1.1`（或 `REPETITION_PENALTY=1.1`）可自定义数值；
  接受的有限数值范围为 `(1.0, 2.0]`。
- `--no-repetition-penalty`、`--set REPETITION_PENALTY=0`、`1.0` 或空值会关闭该功能。
  注意 `1` 启用默认值 `1.05`，而 `1.0` 关闭该设置。

启用时 Launcher 会传入
`--override-generation-config '{"repetition_penalty": <value>}'`，作为请求未显式
指定 `repetition_penalty` 时的服务端默认值；请求里显式设置的
`repetition_penalty` 仍然优先。`--print-config` 会显示解析后的值（`off` 或具体
数值）。

## SWA 下一轮前缀保留

前缀缓存通常只复用已完成请求的全注意力 KV 块；滑动窗口 KV 块在请求结束时释放，
因此同一对话的下一轮会重新计算窗口。SM75 镜像包含一个可选补丁，移植自
lepoulet1 的
[VLLM-SM75-lepoulet](https://github.com/lepoulet1/VLLM-SM75-lepoulet)
（Apache-2.0，commit `7851c990bcb4c087ba85b056b4084b5dc32e12e7`，
`docker/sm75/patches/kv_cache/swa-next-turn-retention.patch`）。请求释放块之前，
补丁会缓存滑动窗口尾部，并把前缀检查点刷新到空闲队列最近使用的一端。

这是 Launcher 的全局设置，不是路线 Profile 字段，默认关闭。它要求开启前缀缓存，
并在 EAGLE/MTP 投机解码（`use_eagle` 组）时跳过；Muse INT4/FP8 上的 DFlash2 受支持。
该选项作用于滑动窗口注意力组，适用于 Muse 等含 SWA 层的路线；Qwen4、Qwen3.5/3.8
等全注意力+线性注意力混合路线不含 SWA 层，开关不会改变其缓存行为。使用
`--prefix-cache-next-turn-retention 1`（或
`--set PREFIX_CACHE_NEXT_TURN_RETENTION=1`）开启；launcher 会向容器导出
`VLLM_SWA_NEXT_TURN_RETENTION=1`。用
`--prefix-cache-retention-interval N`（或
`--set PREFIX_CACHE_RETENTION_INTERVAL=N`）设置检查点间隔；该值应为非负的
block size 倍数，`0` 表示保留语义检查点。关闭前缀缓存时开启下一轮保留，或间隔
不是数字时，launcher 会报错拒绝。

```bash
./launcher.sh \
  --profile muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-1x1M-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-INT4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-INT4-assistant \
  --gpu-devices 6,7 --tp-size 2 --mode fast \
  --prefix-cache-retention-interval 17920 \
  --prefix-cache-next-turn-retention 1 \
  --print-config
```

用 `--print-config` 核对效果：它会显示 `Prefix retention: next-turn on,
interval 17920`，并在服务命令中加入 `--env VLLM_SWA_NEXT_TURN_RETENTION=1`。
去掉 `--print-config` 即启动服务。

在同一 PCIe switch 的 2 × T10 上，以 Muse-Glimmer 1.5 30B INT4（TP2、DFlash2/7、
`dflash2-int4kv-1x1M-text-image.env`、fast 模式、贪心解码、保留间隔 17,920、
3 个随机种子）实测：在同一补丁镜像上开启下一轮保留后，第 2 轮 7,094-token
提示的前缀复用从 6,848 提高到 7,040 tokens（未缓存 246 → 54，−78.0%；缓存
占比 96.5% → 99.2%），第 3 轮复用从 7,040 提高到 7,104 tokens（未缓存
97–98 → 33–34）。第 2 轮平均总耗时从 0.615 s 降到 0.545 s，第 3 轮从 0.382 s
降到 0.320 s；两个冷启动的 150-token decode 用例为 159.9 与 160.5 tok/s，差异
在噪声范围内。未打补丁的基线镜像在关闭保留时也得到 6,848/246 与 7,040/98 的
缓存计数，且输出与补丁镜像关闭保留时逐 token 一致。第 1 轮 200-token 输出和
decode 输出逐 token 一致；多轮贪心输出在第 2 轮共享前 24–26 个 token 后分叉，
原因是缓存路径与重算路径的 KV 数值不完全相同。该功能仍是仅在上述路线验证过的
可选项，不是默认 Profile 设置；launcher console 在 **缓存** 分类中提供 **SWA
下一轮前缀保留** 开关及保留检查间隔。

## 历史思考

启动器对 **Qwen4 MoE 和 Muse-Glimmer 默认使用 `off`**。这会移除历史助手消息的显式思考字段，
包括同一轮用户请求中之前各次工具调用的思考。当前轮仍可正常思考。

`off` 不改变前缀缓存开关。已开启缓存时，匹配的工具调用和结果仍可复用。
使用 `last` 时，替换上一次保留的思考可能缩短可复用前缀。
参见 [Qwen4 和 Muse 四种策略的 12 轮缓存与延迟实测](thinking-history-prefix-cache.zh-CN.md)。

| 启动路线 | 默认值 | 其他可选项 |
| --- | --- | --- |
| Qwen4-35B-A3B、Muse-Glimmer | `off` | `native`、`last`、`adaptive` |
| Qwen3.6、Qwen3.8、Flash Next、Inkling 2、DeepSeek V4.1 | `native` | `off`、`last`、`adaptive` |
| NemoChonk（独立镜像） | 维持原行为 | 无此选项 |

在启动命令中加入 `--thinking-history native` 或等价的 `--set THINKING_HISTORY=native`
可恢复模型原生行为。通过 `--print-config` 中的 `history=` 核对，重启服务后生效。
显式设置可保存到实例预设，请勿写入路线 Profile。**从旧镜像升级时**，除 `native` 外的
所有策略都需要执行 `./build.sh` 重建镜像，包括 Qwen4 MoE 和 Muse 的新默认值。
启动前检查会确认镜像是否支持该功能。

| 策略 | 传给模型对话编码器的历史 |
| --- | --- |
| `native` | 保留原始历史，由模型原生模板处理。 |
| `off`（Disabled） | 移除所有历史助手消息中的显式思考字段。 |
| `last`（Keep Last） | 仅保留最近一次非空思考，即使它出现了复读。 |
| `adaptive`（实验性） | 仅移除以短片段连续重复为主的思考。 |

过滤发生在各模型渲染对话之前，只处理助手消息的 `reasoning` 和 `reasoning_content` 字段，
保留正文（包括正文中的 `<think>` 字样）、工具调用、参数、ID 和工具结果。
客户端只发送正文时，过滤不会产生影响。模型模板仍可进一步清理思考。
在 Qwen4-35B-A3B 上，仅设置 `preserve_thinking=false` 仍会保留最后一条用户消息之后的工具调用思考。
Muse-Glimmer 1.5 的模板直接读取显式思考字段，不检查这个开关。

`adaptive` 对至少 512 个字符的思考字段，从开头和四分之一、二分之一、四分之三处
查找连续 8 次完全相同的片段。片段长度为 1 至 64 个字符，须含字母、汉字或数字。
若这种连续 8 次的重复块按不重叠方式累计覆盖至少一半字段，则移除该消息的两个思考字段。
这种规则可能漏掉近似重复，也可能误删有意义的重复。请在实际任务中检查多步推理准确率和前缀缓存复用情况。
这些策略不改变 `enable_thinking` 或 `reasoning_effort`，也不能中断当前正在生成的复读。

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

连接器在 prefill 期间会带来固定的每步调度/worker 开销，并不与写入字节数成正比。一次社区 Muse-Glimmer 1.5 30B NVFP4 测试（图文输入、FP8 KV、DFlash2/7、2 × RTX 2080Ti 22 GB、64,000 token prompt）中，启用连接器时 `full`、`fixed:32768` 和 `auto` 三种模式的冷 prefill 均约 36 秒，而不启用连接器约 16 秒；范围策略减少的是磁盘写入量和重启复用范围，不是冷 prefill 时间。该测试中连接器空闲时的可用显存也更低（约 0.69 GB/卡，对照约 1.42 GB/卡），规划 KV 预算时需要预留显存余量。

启用 host IPC（例如 Docker Compose 中的 `ipc: host`）时，CPU 暂存层会映射 `/dev/shm/vllm_offload_<engine_id>.mmap`（适用时还有每个 rank 的分片后缀），大小由暂存分配决定。正常关闭引擎会 unlink 该文件，但容器被直接重启或强杀时，旧 `engine_id` 的文件可能残留；每次重启都会创建新文件，因此 `/dev/shm` 可能按每次重启数 GiB 增长。停止服务后请检查 `/dev/shm`，确认没有运行中的引擎使用对应文件后再手动删除残留的 `vllm_offload_*.mmap`；正在运行的引擎的 mmap 文件不能删除。

Muse-Glimmer 图文路线支持磁盘 KV 缓存。vLLM 0.34.0 曾把引擎内 `kv_role: kv_both` 的 `OffloadingConnector` 当作分离式 KV consumer，使已禁用（`limit=0`）的 `video` 模态看起来像只接收 embedding 的模态，将编码器预算从 4,096 提高到 76,800 tokens，导致启动时的编码器 profiling OOM。共享运行时补丁将 `OffloadingConnector` 排除在该 consumer 判定之外，编码器预算保持 4,096 token。参见 [issue #324](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/324) 与 [vllm-project/vllm#76843](https://github.com/vllm-project/vllm/issues/76843)。
在 2 × T10 主机上，Muse-Glimmer-1.5-30B-INT4 服务重启后的探测请求复用 2,944 与 2,368 个 prompt token（677/677 文件系统块命中，读回 180,244,480 字节），编码器预算保持 4,096 token，未发生启动 OOM。
同一路线的图文探测（图像加短文本，共 342 个 prompt token，其中 164 个图像 token）冷启动创建了 320 个缓存 token，写入 113 个文件共 29 MiB；使用同一磁盘缓存目录重启后，同一图文请求返回 HTTP 200，`cached_tokens=320`、`created_cache_tokens=0`，编码器预算仍为 4,096 token，启动过程未发生 OOM。

### 前缀范围策略

磁盘层按内容寻址的块哈希链保存每个 KV 块，因此只要请求前缀相同，尾部不同也能命中。范围策略决定每个请求持久化和查找多少 token：

| 设置 | 含义 |
| --- | --- |
| `full`（或 `all`，默认） | 缓存完整 prompt 前缀（vLLM 原始行为）。 |
| `KV_DISK_CACHE_SCOPE=auto`（可选开启） | 与最近 `auto:<window>` 个已完成的 prompt prefill（默认窗口 `30`）比较，取最长公共 token 前缀。如果公共前缀短于 `KV_DISK_CACHE_MIN_TOKENS`（默认 `512`），回退到按 `KV_DISK_CACHE_RATIO`（默认 `75`，即 75%）截取当前 prompt。 |
| `auto:<window>` | 同上，自定义最近完成 prefill 窗口，范围 1–64。 |
| `fixed:<tokens>` 或直接写 `<tokens>` | 只缓存前 N 个 prompt token。 |
| `ratio:<fraction>` 或 `ratio:<percent>` | 缓存 prompt 的前 N 比例；`KV_DISK_CACHE_RATIO` 是默认比例（`75` 或 `75%` 表示 `0.75`）。 |

最终范围会被限制在 prompt 长度内，并向下同时对齐到连接器的哈希步长与所有 KV 分组 chunk 边界（含 SWA/Mamba），同时把范围边界保留为 SWA/Mamba 稀疏存储检查点，因此在边界处查找在重启后仍可命中。存在旧式 EAGLE/MTP 草稿分组（未使用 lookahead 哈希）时，查找仍保留 vLLM 的下一 token 证明块校验，因此实际命中会保守地落在所选范围上限以下一个对齐单位（混用更粗分组 chunk 时还可能继续向下取整）；存储会在范围上限内保留一段密集的 SWA 尾部，使降级后的边界及其证明块都存在；若证明位置的下一 token 不同，则会丢弃未校验的尾部，不会复用陈旧草稿 KV。`full` 保持默认且维持上游行为。`auto` 的比较历史仅存在于每个引擎进程的内存中（最多 64 个已完成 prompt prefill；`auto:<window>` 最多检查最新的 64 个），不跨重启持久化，也不在连接器实例间共享；因此重启后的第一个请求走比例回退。只有完整 prompt prefill 完成后才会记录；中止、失败、被忽略或仅部分计算的请求不会进入历史。该策略面向 agent 工作负载：每个请求共享固定的 system prompt，仅尾部上下文变化；第一个请求先按比例预热缓存，后续请求把持久化和查找收窄到公共 system-prefix 边界。由于持续增长的多轮对话可能要等下一轮才持久化最新尾部，需要立即持久化尾部时请使用 `full`；已知固定共享长度时可用 `fixed:<tokens>`。

Launcher 控制台的 **System → paths → Disk KV cache directory** 可指定磁盘目录，**Settings → Cache** 提供上述三个范围字段；这些值会保存到 launcher 状态，也可用 `--set` 传入。

```bash
./launcher.sh \
  --model-dir /path/to/Qwen3.8-27B-AWQ-INT4 \
  --gpu-devices 0,1,2,3 --tp-size 4 \
  --set KV_DISK_CACHE_DIR=/path/to/ssd-cache \
  --set KV_DISK_CPU_BYTES=4294967296 \
  --set KV_DISK_CACHE_SCOPE=auto \
  --set KV_DISK_CACHE_RATIO=75 \
  --set KV_DISK_CACHE_MIN_TOKENS=512 \
  --print-config
```

去掉 `--print-config` 即可启动。启用后 launcher 会要求打开前缀缓存，并设置稳定的 `PYTHONHASHSEED`。停止服务前应等待 `vllm:kv_offload_tiering_active_cascade_jobs` 回到零。重启后可查看 `vllm:external_prefix_cache_hits_total`，以及文件系统层的 `vllm:kv_offload_tiering_chunk_hits_total`、`vllm:kv_offload_tiering_read_bytes_total`。

已在 2 × T10 主机用可选开启的 `auto` 范围验证重启后的磁盘复用：Qwen4-35B-A3B-W4A16 两个请求均复用 2,304 个 prompt token（文件系统块命中 6/6）。

checkpoint 内容指纹默认缓存到 `.cache/checkpoint-fingerprints`。只有解析后的
目标/草稿根目录、完整文件集合以及每个文件的设备/inode/大小/mtime/ctime 均完全
匹配时才会复用缓存摘要；任何文件变化或损坏缓存都会触发完整重算。可用
`CHECKPOINT_FINGERPRINT_CACHE_DIR` 调整缓存目录，或设置
`CHECKPOINT_FINGERPRINT_CACHE=0` 关闭缓存。
