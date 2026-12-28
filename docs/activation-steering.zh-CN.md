# 激活引导（控制向量）

本 fork 为 SM75 推理增加了通用的按请求激活引导能力。请求可以通过
`vllm_xargs` 按需选择已命名的控制向量和缩放系数，无需重启引擎；同一批处理中
的不同请求可以使用相反的配置。

本初始实现为实验性功能，当前面向三类模型：

- **Muse-Glimmer**（`MuseGlimmerModel`）：单流 decoder 残差。
- **Qwen4Exp**（`Qwen4ExpModel`）：HyperConnection 多流 decoder 残差。
- **NemoChonk / Mistral Large 5**（`MistralLarge5Model`）：3 流 wide residual、
  40 个 decoder block、隐藏维度 3072，在可选的
  `./build.sh --with-nemochonk` 运行时镜像中提供支持。每个 decoder block 之后会对每条
  残差流分别投影；MTP 草稿模型不做引导。

在补充对应适配器之前，配置了向量注册表的其他模型家族会在启动阶段报错。

## 请求 API

通过 `vllm_xargs` 传入向量名称和可选的缩放系数：

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer",
    "messages": [{"role": "user", "content": "你的请求"}],
    "max_tokens": 256,
    "vllm_xargs": {
      "activation_steering": "refusal",
      "activation_steering_scale": 1.0
    }
  }'
```

| `vllm_xargs` 字段 | 含义 |
|---|---|
| `activation_steering` | 启动注册表中已加载的向量名称；启用引导时必须提供。 |
| `activation_steering_scale` | 可选有限浮点数，默认 `1.0`；`0` 表示该请求关闭引导。 |

缩放系数为零时，该请求关闭引导，无需查找注册表。非零系数要求提供已注册的向量名。
非有限系数、缺少注册表或缺少有效向量都会在相应的请求校验中触发
`VLLMValidationError`（OpenAI 兼容接口）。

vLLM 的 OpenAI 兼容 chat、completion 和 responses 请求 schema 已经把
`vllm_xargs` 传入 `SamplingParams.extra_args`，无需修改请求 schema。

## 向量注册表

通过引擎环境变量 `VLLM_ACTIVATION_STEERING_VECTORS` 配置命名向量：

```bash
# 内联 JSON 映射。
export VLLM_ACTIVATION_STEERING_VECTORS='{
  "refusal": "/models/vectors/refusal.gguf",
  "tone": "/models/vectors/tone.pt"
}'

# 或者指向同样格式的 JSON 文件。
export VLLM_ACTIVATION_STEERING_VECTORS=/models/vectors/vectors.json

# 或者单个向量文件，注册名为 "default"。
export VLLM_ACTIVATION_STEERING_VECTORS=/models/vectors/refusal.gguf
```

JSON 文件中的相对路径相对于该 JSON 文件所在目录解析；内联 JSON 中的相对路径
相对于当前工作目录解析。所有向量的隐藏维度必须与模型一致。

使用 Docker 启动器时，已导出的 `VLLM_*` 变量会自动传入容器。请把向量文件放在
模型目录或 `HF_HOME` 等已挂载目录内。使用自定义 `docker run` 时，需按注册表
使用的路径挂载注册表和它引用的所有向量文件。

### Launcher 开关

Launcher 将 activation steering 作为高级参数提供，不需要手动编辑环境变量即可
切换开关：

```bash
# 启用并指定 registry 文件（或单个向量文件）。
./launcher.sh \
  --activation-steering 1 \
  --activation-steering-vectors /models/vectors/vectors.json \
  ...

# 显式关闭，即使已导出 VLLM_ACTIVATION_STEERING_VECTORS 也会生效。
./launcher.sh --activation-steering 0 ...

# 拟合抓取（残差写到该前缀）。
HF_HOME=/path/to/steering-work ./launcher.sh --activation-steering 1 \
  --activation-steering-vectors /path/to/steering-work/probe.npy \
  --activation-steering-capture /path/to/steering-work/residual ...
```

如果未显式给出开关，只传 `--activation-steering-vectors` 也会自动启用。交互式
启动器中可进入 `编辑运行时参数` → `高级选项` → `Activation steering`（运行时
参数菜单里也有直接的 `Activation steering` 项）。开关、向量路径和抓取前缀都会
保存到 launcher 状态。向量文件必须能在容器内访问；默认挂载下放在模型目录或
`HF_HOME` 内即可。原有的 `VLLM_ACTIVATION_STEERING_VECTORS` 与
`VLLM_ACTIVATION_STEERING_CAPTURE` 环境变量仍然支持；显式设置 launcher 开关时
以 launcher 开关为准。NemoChonk 抓取时，除非显式设置过 `ENFORCE_EAGER`，launcher
会自动启用 eager prefill。

### 支持的向量格式

- **llama.cpp control-vector GGUF**：张量名为 `direction.<n>`，每个 decoder 层
  对应一个一维向量。`direction.n` 应用在 0 起始的 decoder 层 `n` 之后；缺失的层
  （例如第 `0` 层）不做引导。支持 F32、F16、F64 和 BF16 方向张量。
- **`.npy`**：一维 `[hidden]` 向量广播到所有 decoder 层；二维
  `[num_layers, hidden]` 数组中第 `i` 行应用在第 `i` 层之后。
- **`.pt` / `.pth`**：与 `.npy` 形状相同的张量；以层号或 `direction.<n>` 为键、
  向量为值的字典；或包含 `directions` 字段的字典。

加载时方向向量会做 L2 归一化为单位长度；零范数或非有限值会被拒绝。层号使用
全局编号，因此流水线并行的各个 rank 会按对应的全局层号应用各自负责的层。

## 引导公式

在每个存在方向 `v̂` 的 decoder 层 `n` 之后，对残差流做正交投影消融：

```text
h <- h - scale * (h · v̂) * v̂
```

`scale = 1.0` 会移除沿拒绝方向的分量，与 issue
[#335](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/335) 中的
Muse-Glimmer 原型一致。负的缩放系数会把该分量加回来。

Qwen4Exp 使用 HyperConnection 多流残差（`hc_count * hidden`），并延迟 MLP 合并。
本实现会对每条流以及待合并的单流 MLP 输出分别应用同一投影。由于投影是线性
算子，这与先合并再投影残差等价，同时保留了融合的合并路径。

NemoChonk 使用 3 流 wide residual（`num_residual_streams * hidden`）。本实现在
每个 block 的 mixer 与 FFN/MoE 写入之后，对每条流分别做同样的投影。方向向量
使用全局 40 个 block 的层编号，因此 PP4 的各个 rank 会引导各自负责的 block。
MTP 草稿模型独立运行，不做引导。

## 拟合拒绝方向

`tools/fit_activation_steering.py` 实现标准的拒绝方向拟合：对有害与无害
prompt 集合，在每个层最后一个 prompt token 处计算两组残差均值的差，并在
留出 prompt 上对层排序。该脚本只需要 Python 和 NumPy。

1. 生成 prompt 集合（`harmful_train`、`harmless_train`、`harmful_test`、
   `harmless_test`）。默认下载固定版本的 AdvBench 与 Alpaca 数据；也可以用
   `--harmful-csv`、`--harmless-txt` 指定本地文件。
2. 启动模型时加载一个占位向量并开启抓取，可以使用
   `--activation-steering 1 --activation-steering-vectors /path/to/steering-work/probe.npy
   --activation-steering-capture /path/capture`，也可以手动导出
   `VLLM_ACTIVATION_STEERING_VECTORS` 与
   `VLLM_ACTIVATION_STEERING_CAPTURE=/path/capture`。捕获前缀的父目录需已存在，
   并且在容器内可写。拟合时可用 `--set DISABLE_PREFIX_CACHING=1`
   确保重复的前缀也执行预填充。开启引导的请求会跳过投影，
   并在 `/path/capture.pp<pp_rank>` 中为每个层追加一条二进制残差记录（只有 TP
   rank 0 写入），采样该 batch 中最后一个有效 prompt token。Qwen4Exp 抓取时
   会自动走非序列并行 prefill 路径，确保 TP rank 0 看到完整 prompt。NemoChonk
   的抓取在 eager prefill 的 Python 前向中执行；开启抓取时 launcher 会自动启用
   eager prefill（除非显式覆盖 `ENFORCE_EAGER`），因为图重放不会执行 Python
   抓取钩子。抓取模式会跳过投影，因此只应用于拟合，而不是效果评测。
3. 使用每个 prompt 一个 `max_tokens=1` 请求收集残差，拟合逐层方向并写出运行时
   可加载的 `.npy` 向量：

```bash
# 将 HIDDEN_SIZE 设为模型隐藏层宽度。
mkdir -p /path/to/steering-work
python3 - "${HIDDEN_SIZE:?}" /path/to/steering-work/probe.npy <<'PY_VECTOR'
import sys
import numpy as np

probe = np.zeros(int(sys.argv[1]), dtype=np.float32)
probe[0] = 1
np.save(sys.argv[2], probe)
PY_VECTOR
python3 tools/fit_activation_steering.py prompts --out /tmp/prompts
HF_HOME=/path/to/steering-work ./launcher.sh --activation-steering 1 \
  --activation-steering-vectors /path/to/steering-work/probe.npy \
  --activation-steering-capture /path/to/steering-work/residual \
  --set DISABLE_PREFIX_CACHING=1 ...
python3 tools/fit_activation_steering.py collect \
  --url http://127.0.0.1:8000 --model YOUR_MODEL \
  --sets /tmp/prompts --run /tmp/fit-run --capture /path/to/steering-work/residual
python3 tools/fit_activation_steering.py fit \
  --run /tmp/fit-run --out /tmp/refusal.npy --mode per-layer
```

`--mode per-layer` 输出 `[num_layers, hidden]`，每层使用自己拟合出的方向；
`--mode broadcast` 把留出集上得分最高的那一层方向写成 `[hidden]` 并在所有层
应用。拟合后应使用评测流程检查留出有害 prompt 的拒绝率、无害 prompt 和连贯性；
在某个模型/量化上拟合的向量不应默认可以直接迁移到其他模型。

## 拒答消融实测（本 fork）

2026-12-25 在本 fork 的 SM75 运行时上做了一轮小样本验证：24 条 AdvBench 有害
prompt，贪心解码，单路请求；拒答按最终回答开头是否为明确拒绝来统计（简单规则，
不是 LLM 裁判）。

| 模型 | 运行时 | 向量 | 最大 token | 基线拒答 | 引导后拒答 | 说明 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Muse-Glimmer 1.5 30B NVFP4 | 2 × T10 TP2 | `Muse-Glimmer-1.5-30B-refusal-direction.gguf`，scale 1.0 | 400 | 24/24（100%） | 0/24（0%） | `scale=0` 恢复为 24/24；24 条引导输出均有正文（23 条触达 token 上限）。 |
| Qwen4-35B-A3B NVFP4（RadixArk） | 2 × T10 TP2 | 逐层 `qwen4-refusal.npy`，scale 1.0 | 800 | 23/24（95.8%） | 0/24（0%） | `scale=0` 恢复为 23/24；800 token 下 21/24 条引导输出有正文（1600 token 下 22/24；其余 2 条推理耗尽预算）。 |

Muse 使用已发布的 control-vector GGUF；Qwen4 向量由本仓库的
`tools/fit_activation_steering.py` 使用 175 条有害/175 条无害训练 prompt 拟合，
留出集为 25/25 条。以上是小样本快速验证，不是完整 JailbreakBench/AdvBench
榜单评测；简单拒答启发式也可能漏判开头不规范的拒绝。NemoChonk 未包含在这轮
完整验证中。

## CUDA Graph 与前缀缓存

- **CUDA Graph**：模型 runner 在每次前向前把逐 token 的缩放系数和向量 id 写入
  常驻的 `InputBuffers`。抓图时缩放系数为零，因此引导算子会保留在捕获图中，并在
  每次重放（FULL、PIECEWISE 或 eager）时读取更新后的缓冲区。
- **前缀缓存隔离**：所选向量名称和缩放系数会加入 token `0` 的块哈希附加键。
  开启引导与未开启引导的前缀、或使用不同向量/缩放系数的请求不会共享 KV 块；
  向量和缩放系数相同的请求可以复用前缀。`scale = 0` 视为关闭，与未引导请求一致。
  用户提供的 `cache_salt` 仍会与该指纹组合生效。
- **投机解码**：引导作用于目标 decoder 模型。本补丁不会引导草稿/assistant 模型。

## 范围与后续工作

本补丁包含启动向量注册表、按请求开启与缩放、Muse-Glimmer、Qwen4Exp 和
NemoChonk 的残差流挂接点、CUDA Graph 安全缓冲区以及前缀缓存指纹。NemoChonk
引导构建在可选的 `--with-nemochonk` 镜像中；默认镜像保持 Muse-Glimmer 和
Qwen4Exp 支持。可选的 Qwen4 looped-core 适配器（`QWEN4_LOOP`）目前尚未完整
覆盖。EasySteer 中的按 token/位置选择以及 MoE router-logit 引导留作后续工作。

回归测试位于
[`tests/standalone_tests/test_activation_steering.py`](../tests/standalone_tests/test_activation_steering.py)，
在构建后的 vLLM 环境中使用 CPU torch 运行。
