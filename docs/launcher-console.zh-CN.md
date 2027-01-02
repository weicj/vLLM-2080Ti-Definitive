# Launcher 控制台

Launcher 控制台是全屏、支持鼠标的交互式 Launcher。它与经典数字菜单、
`./launcher.sh --print-config` 和非交互启动共用同一份状态文件、Profile 与启动路径，
因此在控制台里做的修改会同步到所有入口。

![Launcher 控制台首页工作区](assets/launcher-console-home.zh-CN.png)

在仓库根目录运行：

```bash
./launcher.sh                 # 交互式 TTY：默认进入控制台
./launcher.sh --console       # 强制进入控制台（同 --tui）
./launcher.sh --classic       # 经典数字菜单
./launcher.sh --monitor       # 只读 CLI 监控台
```

`--console` 后面的参数会原样传给控制台：

```bash
./launcher.sh --console --lang zh --page chat
./launcher.sh --console --snapshot --width 110 --height 32 --page home
./launcher.sh --console --theme mint --fps 20
```

`--snapshot` 渲染一帧后退出，不需要 TTY，适合截图、冒烟测试和文档。其它参数包括
`--root`、`--log-dir`、`--state-file`、`--profile-dir`、`--template-dir`、
`--ui-state`、`--color auto|always|never`、`--theme`（`dark`、`aurora`、`mint`、`ember`、
`nord`、`tokyo`、`gruvbox`、`rose`、`ocean`、`amber`、`tty`）和
`--page home|models|profiles|topology|settings|monitor|chat|benchmark|system`。旧的
`instances`、`cache` 和 `update` 仍可作为深链使用（`cache` 打开“系统 → JIT 缓存”，
`update` 打开“系统 → 更新”）。
默认主题为 `dark`；`tty` 使用基础 16 色 ANSI 调色板，仅输出普通 SGR 色码（不使用
truecolor 或 256 色转义），适合最小终端/串口控制台。
环境变量覆盖：`LAUNCHER_UI_LANG=en|zh`、`LAUNCHER_UI_STATE=<json>`、
`LAUNCHER_CONSOLE_PYTHON=<python>`、`LAUNCHER_CLASSIC=1`、
`LAUNCHER_INSTANCE_FILE=<json>`、`LAUNCHER_JIT_CACHE_DIR=<dir>`、
`LAUNCHER_JIT_META_FILE=<json>`。
在“系统 → 运行时与目录”中设置的路径会保存在控制台 UI 状态的 `paths` 中并在
下次启动时恢复；`LAUNCHER_JIT_CACHE_DIR` 同时作为 Docker 封装使用的运行时缓存根目录。

控制台只使用 Python 标准库，项目 `.venv` 或系统 Python 3 都能运行；非 UTF-8 终端
会回退到 ASCII 字符。终端至少需要 `72 × 18` 个字符单元格。

## 交互方式

- **鼠标**：点击侧边栏页面、实例行、卡片、按钮、标签、列表行、筛选框和对话窗口；
  滚轮可滚动列表、预览、监控请求表、帮助、更新日志与对话消息。双击模型目录直接使用、
  双击普通目录进入、双击 Profile 直接应用。
- **纯键盘流程**：鼠标能做的每个操作都有纯键盘路径。`1`–`9` 打开工作区页面（首页、模型、
  GPU、配置、设置、监控、对话、性能测试、系统），`8` 打开性能测试页，`9` 打开系统页，
  `0` 直接打开“系统 → 更新”；`Tab` /
  `Shift-Tab` 切页；`L` 中英文切换；`F2` 在全部 11 套配色主题间循环（非实例页也可按
  `T`；实例页 `T`/`P` 为重启）；`F3`/`F4` 或点击侧栏实例行在任意页面切换当前实例；`?` 或 `F1`
  打开帮助；`Ctrl+C` 或非输入状态下的 `q` 会弹出退出确认：`Enter`/`y` 才退出，
  `Esc`/`n` 取消且不会停止正在运行的服务；`Esc` 始终返回上一级菜单
  （输入 → 内容 → 分类 → 侧栏）或关闭弹窗。在对话输入框编辑时，`←`/`→` 始终用于移动文本光标。
  列表行、标签和芯片用方向键/`PgUp`/`PgDn`/`Enter`，筛选框用 `/`，按钮用底部提示的
  字母快捷键，弹窗用方向键/`Tab`/`Enter`/`Esc` 或数字键。
  页面同时只高亮一个焦点面板。在设置和系统页中，`←` 和 `Esc` 返回上一级
  （内容 → 分类 → 侧栏导航），`→` 进入下一级（侧栏 → 分类 → 内容）；`↑↓` 在当前
  焦点面板内移动，`Enter`/`Space` 打开当前项。
- **编辑**：`Enter` 确认/发送；`Esc` 退出输入并返回上一级菜单；`Ctrl+U` 清空输入；对话中
  `Ctrl+J` 换行；所有输入框支持 UTF-8 中文和括号粘贴。
- **弹窗**：输入、选项、确认、消息、更新说明和启动日志弹窗都会压暗背景页面，鼠标与键盘
  均可操作。消息/更新说明弹窗可用 `←/→`/`Tab` 或数字 `1`–`9` 选按钮再按 `Enter`；
  性能测试结果图表用 `y`/`Enter` 生成文本报告，`n`/`Esc` 关闭；更新说明可用
  `↑↓`/`PgUp`/`PgDn` 或滚轮滚动；启动日志可用
  `↑↓`/`PgUp`/`PgDn`/`Home`/`End`、滚轮或右侧拖动滚动条滚动（所有可见滚动条都支持
  鼠标按住拖动）；确认弹窗支持 `Enter`/`Esc` 或 `y`/`n`。启动进行中按 `X` 或点击
  “取消启动”可中止启动；`Esc` 仍只是收起弹窗。

界面语言依次取已保存偏好、`LAUNCHER_UI_LANG`、系统 locale（`auto`）。语言、主题、
思考链预览行数、对话偏好、最近模型目录和启动后自动打开对话等设置保存在
`~/.config/vllm-2080ti/launcher-console.json`（或 `$XDG_CONFIG_HOME` 下）。

## 页面说明

### 首页

显示启动就绪状态、运行服务和启动按钮，并提供可点击的配置摘要（目标/草稿模型、
Profile、拓扑、运行参数）。

- `Q` 打开退出确认，`C` 打开对话，`M` 打开监控，`V` 切换实时指标，`R` 刷新
  GPU；底部提示栏同一排标注 `Q 退出` 与这些快捷键。
- 启动、停止和重启服务刻意不设单键快捷键：请使用界面按钮，或用方向键选中按钮后按
  `Enter`/`Space`。
- 方向键移动当前选中按钮，`Enter` 或 `Space` 触发。
- 服务正在运行时启动会先确认，然后在后台停止旧服务并启动新服务。
- 启动在后台线程中执行 `launcher.sh --non-interactive`，日志弹窗实时显示输出。
  按 `Esc` 收起弹窗但启动继续；首页按钮可再次打开。启动进行中可点击弹窗里的
  **取消启动**（或按 `X`）：控制台会终止启动进程组，并通过 Launcher 停止助手清理
  本次启动新产生的 PID/容器文件，保留日志并标记为已取消（`rc 130`；若仍有进程
  未能停止则为 `131`）。成功后会通过现有监控桥发现
  服务，并可直接切到对话页。
- 启动要求有效的目标模型目录以及 GPU/DP/TP/PP 拓扑；缺失时会弹出提示并提供前往
  对应页面的快捷按钮。
- **运行时镜像构建**：仓库存在 `build.sh` 时，控制台会在后台检查当前 Docker
  运行时镜像（`VLLM_DOCKER_IMAGE`，NemoChonk 家族使用对应镜像）。首页“就绪检查”
  显示镜像是否已就绪。首次交互打开且镜像缺失时会弹出 **构建镜像** / **稍后**
  确认框（不会未经确认自动构建）。在镜像构建完成前，首页用 **构建镜像** 替代
  **启动服务**；此时按启动也会打开同一确认框。构建在后台线程运行
  `./build.sh`（NemoChonk 为 `./build.sh --with-nemochonk`）并显示可滚动日志弹窗：
  `X` 取消构建，`Esc` 收起弹窗，构建成功后弹窗提供 **启动服务** 按钮。
- **实时指标**（`DISABLE_LOG_STATS=0`）：控制台默认开启，便于监控与对话统计速度。
  如需保持已验证的性能路线不变（`DISABLE_LOG_STATS=1`），可在首页或
  “设置 → 服务”中关闭。
- 服务运行后，首页顶部服务行与**服务状态**卡片会显示从启动日志或实时指标读取的
  已分配 KV cache token 总量；可用时还会显示按配置上下文计算的最大并发、
  缓存块数量 × 块大小、KV 精度与前缀缓存状态。

### 模型浏览器

只读检查点浏览器，替代手输长路径。

- 默认从当前目标/草稿模型所在上级、`run-logs/model-*-history` 或常见的
  `~/models` / `workspace/models` 打开。
- 支持面包屑、`Up`、`Home`、`Models root`、`Recent`、手动输入路径弹窗和实时筛选；
  `Target`/`Draft` 切换正在编辑的目标或草稿。
- 键盘：`D` 切换目标/草稿，`U`/`Enter` 使用所选或当前目录，`B`/`←` 上一级，`H`
  主目录，`G` 模型根目录，`R` 最近目录，`M` 手动路径，`C` 清除草稿模型，`/`
  聚焦筛选，`X` 清空筛选。
- 列出检测到 `config.json` 或 `.gguf` 的目录，并显示识别出的模型家族/量化；
  预览栏展示架构、原生上下文、检查点/GGUF 文件信息。
- `Enter` 进入目录（详情按钮可应用模型）；工具栏 `Use this folder`、详情
  `Use as target` / `Use as draft` 应用当前模型。双击模型直接使用，双击普通目录进入。
- 选择目标模型会更新 `MODEL_DIR`、`SERVED_NAME`，并从检查点（`config.json`/GGUF
  元数据）自动推导 `MODEL_FAMILY`、`MODEL_VARIANT`、`QUANTIZATION`。保存的 Profile
  只记录上下文/路线设置，不再写入推导出的元数据；旧式 Profile 元数据不会覆盖当前
  检查点。开启“自动应用匹配的配置”时会推荐并套用最匹配的 Profile；元数据不匹配的
  Profile 仍可作为上下文参考应用。
- **磁盘 KV 缓存目录**（系统 → 运行时与目录，也可在设置 → 缓存中编辑）、
  **配置目录**、**模板目录**、**日志目录**、
  **JIT 缓存目录**（系统 → 运行时与目录）等目录项会打开目录浏览器（标题为
  “选择目录 — 字段名”）：`Enter` 进入高亮文件夹，`U` 或 `选择当前目录` 应用当前
  目录，`M` 手动输入路径（不存在的目录会自动创建），`Esc` 取消并返回。
- **对话模板文件**、**GGUF 文件**、**GGUF 多模态投影器**、**循环式 Qwen4 适配器**、
  **工具解析插件**等文件项会以文件模式打开同一个浏览器（标题为“选择文件 — 字段名”）。
  它同时列出目录与文件（`▸` 目录、`◆` 文件并显示大小）：`Enter` 进入目录或选择高亮
  文件，`U` / `选择文件` 选用该文件，`M` 打开带校验的手动路径弹窗，`/` 筛选，`Esc`
  取消。
- 模型识别与 Launcher 的家族/量化规则保持一致，并且浏览器只读；真正启动前仍由
  Launcher 完成全部校验。

### Profile 浏览器

按当前模型家族和量化方式筛选路线 Profile，默认按目录层级浏览（文件夹在前，`.env`
配置在后），避免大量配置堆成一片。

- 目录层级视图中，`Enter`、双击或 `→` 进入高亮目录；在高亮配置上 `Enter` 或双击应用。
  `←`/`Backspace`/`B` 返回上一级（`Esc` 先返回上一级，到根目录后再退出内容区），
  `G` 回到配置根目录；列表标题显示当前面包屑与数量。目录预览给出目录摘要和
  `进入目录` 按钮；配置预览显示路线字段、拓扑提示、匹配分数与当前激活状态。
- `显示全部`（`A`）会切换成全部配置的平铺排名列表（清除“仅看匹配”，保留搜索筛选），
  同一按钮随后显示为 `目录`，再按一次回到目录层级。目录视图中，搜索筛选（`/` 或点击）
  与 `M` 仅看匹配会保留包含匹配后代配置的目录。
- `↑↓` 选择，滚轮或 `[` / `]` 滚动预览。
- `Save current as profile…` 会把当前配置以符合 schema 的 `.env` 保存到
  `<profile-dir>/<family>/user/`（必需字段自动补安全默认值）并设为当前配置（`S`）；
  `C` 清除 Profile 负责的字段同时保留 Launcher 级设置和显式编辑的值；`R` 刷新列表。
  切换到其他模型家族的 Profile/模型时，会同时从状态和后续 `--set` 参数中移除不兼容的
  模型专属设置（例如 `QWEN4_*`、`MUSE_*`、`NEMO_*`、`GGUF_*`、
  `DECODE_CONTEXT_PARALLEL_SIZE`），即使此前显式改过也会清理。
- `配置向导`（`W`）会为当前目标模型打开 Profile 建立向导：并发数（`MAX_NUM_SEQS`）、
  是否启用投机解码（AR，或 DFlash2 / DSpine2 / DSpark / MTP，对应预测数默认
  7/7/7/3，按需确认草稿模型）、KV 精度、是否多模态及单图预留 token 数（默认按模型
  支持的最大值，例如 Muse 为 4096）、预填充 chunk 大小（`MAX_BATCHED_TOKENS`，默认
  2048）、是否使用自动 KV 分配或填写固定 `KV_CACHE_MIB`、显存利用率 `GPU_UTIL`
  （默认 0.9，必须严格小于 1.0，支持 0.9999999 等极值）、单会话目标上下文（默认
  262144），以及分配失败时是否自动回退。回退支持并发优先（保住
  `MAX_NUM_SEQS`、调小上下文）或上下文优先（保住 `MAX_MODEL_LEN`、降低并发），
  先把可用 KV token 容量保守向下取整再重算；若启动阶段出现 GPU 显存不足（例如
  CUDA Graph 捕获 OOM），向导会以 0.02 为步长降低 `GPU_UTIL`（最低 0.50，
  最多 5 次）并重试，再进入 KV 容量回退。向导会用生成的值自动启动服务，启动失败
  按所选模式保守重试，启动通过后提示保存 Profile；保存名可修改，默认格式如
  `dflash2-fp8kv-2x262K-text-image.env`（上下文使用十进制千位，262144 写作 262K）。
  **配置向导** 按钮以加粗高亮样式单独排列在 Profile 操作按钮下方，便于一眼找到。

### GPU 选择

**GPU** 工作区用于选择计算用 GPU，并设置其并行布局（DP × TP × PP），
沿用合并进来的 DP 布局能力。

- 在 Compute GPUs 列表中用鼠标勾选 GPU；键盘用 `[` / `]` 移动 GPU 焦点、`G` 切换
  当前 GPU；或用 `M` 手动编辑 `GPU_DEVICES`。停留在 GPU 工作区或实例页时，后台会
  自动刷新 `nvidia-smi` 的显存与利用率且不阻塞输入；`R` 可立即强制刷新。焦点行与
  已选 GPU 使用不同高亮。
- 选择 `DP`（所选 GPU 数的合法因数）以及匹配的 `TP × PP` 布局，始终强制
  `DP × TP × PP = 所选 GPU 数`。`D` 切换 DP，`P` 切换 TP/PP，方向键也可切换。
- 首次选择 `DP > 1` 时会弹出多副本确认提示：vLLM 内的并发数与 KV 容量均为单副本
  设置，实际并发总数与 KV 大小为副本数量的倍数；设置并发上限时请按“目标总体并发数
  / 副本数”折算。仓库随附的 Profile 可无缝用于 DP 模式，无需进一步手动拆分（实际
  并发数与可用 KV 空间会乘以 DP 数）；如需服务隔绝请使用左下方的多实例模式管理。
  可在弹窗中勾选“不再提示”。
- Rank 布局卡片输出与 `launcher.sh` 的 `format_tp_rank_groups` 相同的从 0 开始的
  DP/PP/TP 分组，每个 DP/PP 组占一行，PP 组竖向排列。
- `拓扑推荐` 调用 `tools/recommend_gpu_topology.py`（`O`），在结果有效时采用推荐
  GPU 顺序；探测不可用时保留当前顺序并提示。
- 没有 `nvidia-smi` 时，`GPU_DEVICES` 中已有设备仍可勾选，也可以手动输入设备编号。

### 设置

分类浏览、点击即编辑；分类按功能 MECE 拆分，模型专属分类放在二级菜单最下面，
与其他分类一样正常显示、不做高亮（右侧三级菜单已经标明所选模型家族的专属选项）：
- **运行**：启动模式、vLLM 优化级别 `-O0`..`-O3`（或默认）、注意力后端、量化方式、
  模型变体、PLE 布局，以及按模型家族显示的运行时后端偏好：SM75 优先 Humming
  （`VLLM_SM75_PREFER_HUMMING`，关闭时 Qwen SM75 家族使用 Marlin）与
  DeepSeek GGUF Marlin（`DEEPSEEK_MARLIN`，仅 DeepSeek V4.1）。
- **服务端点**：API 端口、对外模型名、服务范围（`local`/`lan`）、允许的 API Origin。
- **上下文与并发**：上下文 token（`MAX_MODEL_LEN`）、YaRN 上下文扩展、GPU 显存比例、
  最大并发序列、最大批处理 token、长 prefill 阈值、prefill 调度间隔，以及
  NemoChonk 的 SM75 indexer 快速 prefill token 阈值。`MAX_MODEL_LEN` 与 YaRN 相邻。
- **缓存**：KV 精度（含 `nvfp4`、`fp8_ds_mla`、`nvfp4_ds_mla`、TurboQuant 与
  int4/int8 变体）、KV 容量/布局、解码上下文并行度 `DECODE_CONTEXT_PARALLEL_SIZE`
  （仅支持的架构显示）、前缀缓存（只保留唯一的 `ENABLE_PREFIX_CACHING` 开关；
  旧 `DISABLE_PREFIX_CACHING` 状态会自动迁移，不再显示冲突的第二个开关）、
  前缀保留检查间隔、SWA 下一轮前缀保留、混合 KV 管理切换、Mamba 缓存模式、磁盘 KV 缓存目录（打开目录浏览器）、CPU
  暂存字节数、磁盘前缀范围（`auto`/`full`/`fixed:N`/`ratio:R`）、自动回退比例与
  最小共享 token 数，以及 NemoChonk 和 Muse INT4 KV 的 FlashInfer 整段 KV 暂存预算（MiB）。
  Muse INT4 的暂存预算属于 Launcher 级设置，保存在 Launcher 状态/实例预设中，不写入路线 Profile。
- **投机解码**：投机方式（`none`/`mtp`/`dflash`/`dflash2`/`dspark`）、token 数、
  草稿模型路径（打开草稿浏览器）、草稿采样方式、草稿注意力后端/KV 精度、草稿 TP 大小、
  本地 argmax 归约、FlashInfer 投机 `seq_lens` 预取（`VLLM_DFLASH_PREP_SEQ_LENS`）；
  逐请求投机指标属于诊断项，放在最后。
- **并行**：Qwen4 布局与 PP 层切分（校验合计 40）、Muse 布局与层切分（校验合计 52）、
  NemoChonk 布局与层切分（校验 4 段合计 40）、自定义 all-reduce 模式（`auto`/`off`）、
  支持架构的解码上下文并行，以及 NCCL P2P 级别（`NCCL_P2P_LEVEL`）。界面只保留这一个 all-reduce 控件；旧的
  `DISABLE_CUSTOM_ALL_REDUCE` 状态会自动迁移为 `CUSTOM_ALL_REDUCE_MODE=off`，
  不再显示冲突的第二个开关。
- **对话**：chat template 预设/文件、默认模板参数、reasoning 模式/解析器、
  重复惩罚（[`REPETITION_PENALTY`](non-interactive-launch.zh-CN.md#重复惩罚)，输入 `0` 关闭（默认）、`1` 启用 1.05，或自定义为 `1.1` 等）、自动工具选择、工具调用解析器/插件、
  严格工具调用、prompt token 明细。
- **多模态**：消息类型（`text-only`/`text+image`）、每条请求最多图片数
  （`MM_IMAGE_LIMIT`）、单图最大图像 token 数（即 `MM_PROCESSOR_KWARGS` 中的
  `images_kwargs.max_image_tokens`，Muse 系列显示）、多模态处理器参数 JSON 与
  多模态限制 JSON。
- **服务**：实时指标（`DISABLE_LOG_STATS`）、eager/异步开关、超长上下文、
  编译/附加配置 JSON。实时指标属于运行时服务参数，因此放在设置而不是系统。
- **激活引导**：激活引导开关、向量文件/JSON、采集前缀。
- **高级（全部参数）**：列出当前状态/Profile 中与所选模型家族兼容的所有键，布尔项直接
  切换，其余按文本编辑；其他架构的模型专属键与功能分类一样隐藏。顶部一行打开自定义
  `KEY=VALUE` 覆写编辑器；在任意设置分类按 `A` 也可打开同一编辑器。覆写参数通过
  `--set` 传入，`VLLM_*` 覆写会转发进运行时容器。
- **模型专属**（左侧最下面，普通样式）：只系于单一架构且不属于功能组的选项，例如
  Qwen4 循环/适配器/MoE Top-K/校准与 GGUF QSA/expert/文件选项。按所选模型家族过滤；
  未选模型时只显示“请先选择模型”提示；所选架构没有独立专属项时提示其模型专属设置仍
  保留在对应功能组中。

在标准镜像中，在 **设置 → 对话** 通过[历史思考](non-interactive-launch.zh-CN.md#历史思考)选择传给编码器的历史思考。
Qwen4 MoE 和 Muse-Glimmer 默认使用 `off`，其他标准镜像路线默认使用 `native`。
NemoChonk 使用独立镜像，不提供此控制项。
`off` 保留工具调用和结果，当前轮仍可思考，相同前缀仍可命中缓存。
参见[连续工具调用的缓存实测](thinking-history-prefix-cache.zh-CN.md)。

属于 KV、并行等功能组的模型专属设置（例如 KV 中的 `NEMO_KV_GPU_MIB`、并行中的
`QWEN4_PARALLEL`/`MUSE_PARALLEL`）留在原分类中，排序到最前，并使用相同的专属底色、
`◆ 模型` 徽标和前导标记；当前模型家族不支持的字段直接隐藏而不是禁用展示，切换配置/模型
时也会清理此前家族遗留的值。

右侧面板会标明当前分类；空值显示为**默认**而不是“未设置”。键盘操作：同一时刻只高亮
当前焦点面板，`←` 返回上一级（内容 → 分类 → 侧栏），`→` 进入下一级
（侧栏 → 分类 → 内容），`↑↓`/`PgUp`/`PgDn` 在当前面板内移动，`Enter` 或 `Space`
编辑，滚轮滚动。数字项右侧提供可点击的 `<` / `>` 步进按钮，聚焦后按 `-`/`+`、`[`/`]`
或 `<`/`>`（编辑弹窗内同样可用）按阶梯快速调整：`MAX_MODEL_LEN` 按 2 的幂，
`MAX_BATCHED_TOKENS` 按 `4×2^k` / `3×2^k`，其它并发、KV、GGUF、投机解码与超时字段
也各有合理阶梯；`Enter` 仍可精确输入。
- 开关立即生效；选项弹出窗口（带“自定义…”可输入自由值）；整数/小数输入会先校验；
  每次修改立即写入共享的 Launcher 状态文件；路径通过参数/环境变量传给启动流程，
  其它启动器参数（包括状态/Profile 中出现的 `ACTIVATION_STEERING_*`、`QWEN4_*`
  等新版参数）通过 `--set` 传入非交互启动。

### 性能测试

![Launcher 控制台性能测试工作区](assets/launcher-console-benchmark.zh-CN.png)

**性能测试**工作区位于对话与系统之间（数字键 `8`），对当前运行中的 OpenAI 兼容端点
执行吞吐测量；“测试设置”区域列出四个测试集，每项左侧有勾选框，默认勾选标准、并发与
真实任务，长文稳定性测试默认不勾选。测试集下方是 `[ 开始测试 ]` 按钮；思考、温度以及
（服务支持时）并发数控件与“开始测试”并排一行，仅在窄终端自动换行，图表与取消按钮在
下一行。勾选长文稳定性测试会先弹出警告确认，因为完整档位可能耗时较长；取消勾选无需确认。
温度可用 `,`/`.` 或“温度” `-`/`+` 按钮在 `0`–`2` 间以 `0.1` 步进调整
（默认 `0`）。思考模式按模型能力提供：可关闭思考的模型通过
`chat_template_kwargs.enable_thinking` 切换关闭/开启；Muse 模型无法关闭思考，提供
`reasoning_effort` 的 `low`/`medium`/`high`/`xhigh` 档位，以最低档 `low` 为默认。
可用 `[`/`]` 或“思考” `-`/`+` 按钮循环允许的模式。请先在首页启动服务；没有可用服务时
页面会给出启动提示。测试在后台线程运行，切换页面不会中断，进度与结果卡片会实时显示
步骤和日志。
进度日志、测试项名称、备注、结果弹窗与保存的报告都按当前界面语言实时渲染，因此测试
运行中或结果弹窗打开时切换语言，性能测试数据会立即同步切换。

1. **标准单会话连续复读**（`/v1/completions`，使用唯一前缀复读 `1 2 3 4`）：
   4K/128 预热后测三轮取中位数；32K/512 预热后测一轮，与仓库 Profile 测速口径一致；
   按所选温度执行，原始补全接口不受对话思考设置影响。Prefill 从收到响应头计时到首个
   token（服务端提供逐请求指标时优先采用引擎 TTFT）。
2. **并发共同复读解码**：每路 4Kpp/4Ktg，使用相同的复读序列；并发路数可用 `+`/`-` 调整
   并限制在 `min(MAX_NUM_SEQS, 16)`（范围 2–16），同时使用所选温度。仅当服务允许至少
   2 路并发（`MAX_NUM_SEQS >= 2`）时才运行；`MAX_NUM_SEQS=1` 时该组禁用并标记为已跳过。
   Prefill 统计从收到响应头到最后一个请求收到首 token 的输入合计吞吐；decode 统计共同
   解码窗口，图表柱为每路平均，小字标注合计吞吐。
3. **真实任务**：使用 Chat completions 测试**代码**、**科学计算**、
   **英文科幻小说** 与 **中文武侠小说**（中文散文）。
   提示词由真实任务上下文构成，输入上限约 2K token，输出上限 16K token，遇到 EOS 可提前
   结束；请求使用所选温度，并显式打开思考输出（`include_reasoning=true`）。提示词要求
   正文为干净的题型输出：代码任务只输出纯 Python 源码，科学计算只输出 LaTeX 公式推导，
   英文科幻小说只输出英文小说正文，中文武侠小说只输出中文散文正文。任务选择偏向具体、可预测的
   内容，以提高投机解码接受率：LRU 缓存模块、分部积分计算、简单的月球基地维护机器人
   场景，以及情节顺序明确的春日公园短文。每次请求使用唯一
   `cache_salt` 隔离缓存，因此不在提示词中插入可见运行标签。开启思考时，
   reasoning 与 content 增量分开计时：柱状图柱为正文解码速度，小字标注思考链速度；思考
   token 数优先取流式 `completion_tokens_details`。Prefill 从收到响应头计时到首个思考或
   正文 token 作为默认口径；真实任务还会用 Chat 实际渲染后的 prompt token IDs 发起一次
   带唯一 `cache_salt` 的单 token 无缓存 `/v1/completions` 复测，排除流开始前的 Chat
   模板、分词与 parser 初始化开销；服务端返回逐请求计时指标时优先采用引擎 TTFT
   （`metrics.time_to_first_token_ms`），复测不可用时回退到响应头计时。这样真实任务
   prefill 速度可与复读测试比较。结果记录流式 usage 中的实际 prompt/completion token 数。
4. **长文稳定性测试**：使用原始 `/v1/completions` 接口和复读序列 `1 2 3 4`，
   从 `16K/256`、`32K/256`、`64K/256`、`128K/256`、`256K/256`、`512K/256`、
   `1M/256` 逐档连续续写 256 token，并停在服务上下文上限
   （`MAX_MODEL_LEN`；快照未提供时取分词器 `max_model_len`）。若上限落在两档之间
   （例如上下文为 370K），最后追加满上下文档 `370K/256`，输入 token 数为上限减去
   256。每档使用唯一前缀，按所选温度执行，并记录实际 prompt/completion token、
   prefill/decode 速度、引擎单步时间与满上下文说明；无法获取上下文上限时跳过该组并
   给出明确说明。

按键与按钮：`R` 或 `[ 开始测试 ]` 运行当前勾选的测试集（未勾选会给出提示）；
`S`/`C`/`W`/`G` 分别勾选/取消标准单会话、并发共同复读、真实任务、长文稳定性测试；
勾选长文稳定性测试会弹出警告确认（`Enter` 确认勾选，`Esc` 取消）；
`+`/`-` 调整并发路数，`[`/`]` 切换思考模式，`,`/`.` 调整温度，
`X` 取消当前运行，`V` 重新打开上次结果图表；`Esc`/`←` 返回侧栏导航。单个测试项失败会
记录错误并继续执行其余项。

测试完成后弹出从上到下的柱状图：每根柱表示正文 decode 速度（`tok/s`），下方以小字标注
prefill、连续复读任务的引擎单步时间（`引擎 N ms`）、真实任务接受率（`接受 N%`），
开启思考时同时标注思考链速度；所选长文测试档位另在柱状图下方按输入长度从左到右成对展示
prefill 与 decode 柱状图（各自按峰值缩放），并在底部标注输入长度。服务上报投机解码指标时，每个真实任务行记录草稿接受率
与平均接受长度：图表在真实任务 prefill 旁标注 `接受 N%`，报告列出四项接受率及每行的
平均接受长度。连续复读与并发解码行记录一个引擎单步时间（相邻流式解码 chunk 的平均
间隔；服务上报 `metrics.speculative_decoding.num_spec_steps` 时按其校准），标注在
prefill 右侧并写入报告摘要、结果备注与 4K/128 各轮明细。
弹窗同时询问是否生成总体文本报告：选择
`[ 生成文本报告 ]`（或按 `y`）会写入
`<日志目录>/benchmark-report-YYYYMMDD-HHMMSS.md`，包含 CPU、内存、GPU 设备、PCIe
代际/宽度与理论单向带宽、`nvidia-smi topo -m` 卡间拓扑与 NVLink 状态、项目与运行时
版本、模型/Profile/运行时参数、温度与思考模式、测试开始/结束时间与耗时、完整结果表
（含正文与思考链速度、引擎单步时间、投机草稿接受率与平均接受长度、长文测试行与汇总以及 4K/128 各轮明细）
以及整体结果和测试口径说明；选择
`[ 关闭 ]`（或 `n`/`Esc`）则不写文件直接关闭。

### 系统（运行时与目录 + 启动与运行环境 + 外观与界面 + 更新 + JIT 缓存 + 帮助 + 关于）

周边环境维护独立放在**系统**工作区（按 `9`，或 `0` 直达“更新”），不再混入服务模型本身的
设置。系统页包含七个面板，焦点导航与设置页一致：

- **运行时与目录**：控制台/启动器自身的运行时路径与工具目录。
  - **配置目录**、**模板目录**、**日志目录**、**磁盘 KV 缓存目录**、**JIT 缓存目录**
    可编辑：`Enter` 打开
    目录浏览器（`U` 选择当前目录，`M` 手动输入路径并可创建不存在的目录），修改保存在
    控制台 UI 状态的 `paths` 中，下次启动自动恢复。
  - 修改**日志目录**会迁移控制台状态文件以及后续启动使用的各实例日志/状态目录；
    已有日志文件不会自动搬移。
  - 修改 **JIT 缓存目录**会更新缓存管理器扫描目录，并以 `LAUNCHER_JIT_CACHE_DIR`
    传给 `launcher.sh`，使 Docker 封装把新的 `vllm-docker-*`、`vllm`、`torchinductor`、
    `triton` 与 `flashinfer` 缓存写到该根目录下；已有缓存包不会自动搬移。
  - **运行时根目录**、**工具目录**（`RUNTIME_ROOT/tools`）、**状态文件**、
    **JIT 元数据文件**、**控制台 UI 状态**与**实例注册表**由运行时管理，以只读方式
    展示；激活只读行会提示说明。
- **启动与运行环境**：不改变模型服务运行轨迹的启动器/容器选项：启动超时
  （`START_TIMEOUT`）、跳过启动冒烟测试（`SKIP_STARTUP_SMOKE`）、CUDA 设备顺序
  （`CUDA_DEVICE_ORDER`）。
- **外观与界面**：仅属于控制台自身的偏好——语言、配色主题、思考链预览行数、监控采样
  间隔（默认 0.5 秒，可自定义 `0.1`–`10` 秒）、自动应用匹配配置、启动后自动打开
  对话。这些值保存在控制台 UI 状态文件
  （`launcher-console.json`），不写入服务 Profile 或 `start-manager.state`，
  不会影响模型服务参数；任意页面仍可用 `L`、`T`、`F2` 快速切换语言/主题。
- **更新（运行时更新）**：在 TUI 内运行 `./update.sh`。
  - 启动时默认自动检查一次更新（保存在 UI 状态的 `update_auto_check`；在更新面板按 `A`
    或点击 `自动检查：开/关` 可切换并持久化）。
  - 默认 **正式版（Stable）** 渠道检查并更新 GitHub 最新正式 Release；
    **开发版（Dev）** 渠道跟踪仓库开发分支（默认 `dev`），可检查尚未发布正式版的提交。
    用更新面板中的 `正式版` / `开发版` 按钮或 `S` / `D` 切换；选择保存在 UI 状态的
    `update_channel`，切换后自动检查，摘要与确认框中也会显示当前渠道。
  - 异步调用 `./update.sh --check --json --channel <渠道>`，显示分支/提交/脏状态/upstream/落后提交数
    以及 Release 元数据（`release_name`、`release_notes`、`release_url`；文本模式同时输出
    `Release notes:`）。
  - 发现新版本时先弹出**更新说明**窗口，展示 Release 名称、链接和正文。可用
    `↑↓`/`PgUp`/`PgDn` 或滚轮滚动；用 `←/→`/`Tab` 或数字 `1`/`2` 选择
    `[ 稍后 ]` / `[ 更新… ]`（默认选中“更新…”）。选择“更新…”会再弹出确认框，
    `Enter` 开始更新，`Esc` 关闭。
  - `C` 检查，`U` 确认后更新，`B` 确认后更新并构建（`--build`），`R` 触发构建，
    `N` 重新打开更新说明，`A` 切换启动自动检查，`S` 选择正式版，`D` 选择开发版，
    `PgUp`/`PgDn` 或滚轮滚动实时日志。
    日志卡片按错误/警告着色并在运行中显示 spinner，完成后 toast 报告成功/失败。
  - `./update.sh` 支持 `--channel stable|dev`（简写 `--stable`、`--dev`）、
    `--check`、`--json`、`--yes`/`-y`、`--build`、`--no-build`、`--help`，
    保留本地缓存/日志/虚拟环境/`profiles/local`；正式版归档通过
    `REMOTE_RELEASE_API`（支持 `file://`，便于离线测试）探测 Release，开发版通过
    `REMOTE_DEV_VERSION_URL` / `REMOTE_DEV_COMMIT_API` / `UPDATE_DEV_REF` 探测，
    归档由 `REMOTE_REPO` 获取（Git 工作树会切换到正式版 tag 或快进开发分支）。
    无更新时 `--build` 直接重建当前目录；非交互提示默认接受，除非指定 `--yes`/`--no-build`。
- **JIT 缓存**：按 SHA 管理 JIT 缓存。扫描 `.cache/vllm-docker-*`、`torchinductor-cache`
  与 `triton-cache`（或 `LAUNCHER_JIT_CACHE_DIR`），记录 SHA、大小、文件数、各组件大小、
  路径、模型/Profile 与时间戳；元数据存于 UI 状态同目录的 `jit-caches.json`（可按
  `LAUNCHER_JIT_META_FILE` 覆盖）。点击行或 `↑↓`/`PgUp`/`PgDn` 查看详情；
  `Enter`/双击或 `U` 复用已绑定配置（恢复完整启动快照）；`B` 把当前配置绑定到所选
  缓存；`D`/`X` 确认后删除单个缓存包；`C` 确认后一键清空；`R` 重新扫描。空目录不会
  当作缓存包；删除范围限制在管理的缓存根目录内。成功启动后也会自动绑定启动配置
  （见“缓存绑定到上次启动配置”）。
- **帮助**：控制台内置的完整 Launcher 操作指南，共十一节，覆盖总览、导航与全局按键、
  首页与服务生命周期、模型/GPU/配置、设置、监控、对话、性能测试工作区、系统工作区、
  实例与命令行、文件/安全与排错。可用 `↑↓`、`PgUp`/`PgDn`、`Home`/`End`、鼠标滚轮或拖动滚动条
  滚动；`←`/`Esc` 返回分类列表。任意页面仍可随时按 `?` 或 `F1` 打开紧凑快捷帮助浮层。
- **关于**：从 `PROJECT_RELEASE.env` 与 `VERSION` 读取项目身份和运行时信息：项目名称、
  版本/fork 发布号、作者（`github.com/weicj`）、代码仓库地址、Apache License 2.0、
  上游 vLLM 版本与提交、运行时镜像及标识、硬件目标、控制台组件、文档清单、状态与运行时
  路径，以及衍生版本署名说明。滚动按键与帮助页一致。

### 监控

![Launcher 控制台监控工作区四路并发模拟预览](assets/launcher-console-monitor.zh-CN.png)

*4 路并发 Muse NVFP4 监控工作区模拟预览；吞吐与延迟为示意数值。*

控制台监控复用 `MonitorController`（与独立监控台相同的 `/metrics` 与日志回退），
并增加鼠标交互：

- 路线标签；较宽终端显示大号动态解码 tok/s 数字，旁边显示预填充、TTFT、ITL、请求/秒与
  运行/等待指标；较窄宽度改用紧凑的两行摘要并按可用宽度选择指标，避免直接截断；
  下方是本次会话累计（请求数、输入/复用/输出 token 数与开始
  时间）以及包含模型、布局、模式、Profile、API 和 PID 的紧凑信息行。引擎级
  KV 缓存/前缀信息统一放在下方“槽位与缓存”卡片中，不再在顶部重复。
- **吞吐波形**：最近 60 个采样点的填充式多行 decode（`↓`）与 prefill（`↑`）波形，
  各自标出当前值和本次服务整体峰值 tok/s（仅服务 PID 变化时重置峰值，而不是仅统计
  最近 60 秒；历史卡片副标题仍表示最近 60 秒窗口，llm-visuals 风格的阶梯块填充）。采样会重采样/拉伸到
  卡片完整内部宽度，终端缩放时波形随宽度适配，而不是固定在右侧留下大片空白；
  窄布局空间不足时回退为单行 sparkline。
  实时 prefill 速度优先来自每个引擎步进按调度预填充 token 数递增的
  `vllm:prefill_computed_tokens`（不含缓存 prompt 与 decode token，重算 token 会
  再次计入），长 prompt 在产生首个 token 前也会显示；旧运行时回退到
  `vllm:prompt_tokens`。
- **槽位与缓存**：直接展开每个槽位（`S1`、`S2`…）：上下文 token 数与进度条
  （`上下文 / MAX_MODEL_LEN`）、带前缀的 prefill/decode 速度、该槽位占引擎 KV 缓存池的
  比例，以及对话 usage 上报的前缀复用比例（服务未提供逐槽位 cached token 时显示 `—`）。
  底部紧凑汇总引擎 KV 缓存占用与 token 数、前缀命中率/计数、复用 token 以及缓存几何
  （块大小、dtype、前缀缓存开关）。当前路线正在并发对话时，槽位数据来自各对话窗口的
  上下文、缓存字段与 p/d 速度；否则活跃槽位跟随服务的 running 请求数，容量跟随 `MAX_NUM_SEQS`。
- **最近请求**：按最新在前显示进行中与已完成请求的时间、状态、
  输入/复用 token 数、prefill tok/s、输出 token 数、decode tok/s、TTFT
  和总耗时，并在底部显示自指标起点以来的累计行（请求数与加权 prefill/decode
  速度）。可选列按可用宽度裁剪，其余列自动扩展以保持表头与数值对齐，累计行最多换成
  三行显示，并在滚动条前预留空隙。vLLM 的 Prometheus 端点只暴露聚合计数器/直方图，不提供逐请求轨迹，
  因此已完成行由两次轮询之间的计数器差值重建；进行中的请求固定显示在顶部，状态为
  “生成中”或“预填充”并实时更新——控制台对话流使用实际流式 token 与计时，其他活动
  请求根据 running 指标和累计吞吐推断，完成后替换为“完成/中止”等记录。同一轮询内
  完成的多个请求会合并为一行并显示 `xN` 计数与平均值。`/metrics` 不可用时表格会提示逐请求统计需要
  该端点。
- `←`/`→` 切换路线，`Space`/`F` 冻结/继续，`R` 刷新，`↑↓`/`PgUp`/`PgDn`、
  滚轮和可拖动滚动条滚动最近请求，`C` 打开对话；支持点击和滚轮。冻结时保留
  最后画面并暂停轮询与显卡采样。
- 右上角的 `全屏` 按钮（或 `Ctrl+F`）会把监控页扩展为整个终端，隐藏侧栏/顶栏/底栏；
  点击 `退出全屏`、再按 `Ctrl+F` 或 `Esc` 返回普通工作区；切换页面也会自动退出全屏。
- 指标缺失时显示 `METRICS OFF` / `STATS OFF` 提示，并在可用时回退到日志统计；
  `--monitor` 和 `--monitor-once` 保持兼容。

### 对话

面向 Launcher 并发数的多窗口 chatbot。

- 窗口数量跟随当前 Profile/状态中的 `MAX_NUM_SEQS`（限制在 1–32，可在设置/运行或
  Profile 中修改）。每页最多同时展开 8 个窗口；超过时通过页码按钮切换（用
  `Tab`/`←`/`→` 跨页移动窗口焦点时也会自动翻页）。每个窗口拥有独立历史、输入缓冲、
  折叠状态、滚动位置与速度统计。
- **顶部条**显示来自 `/metrics` 的服务总体 prefill/decode 速度（含实时/冻结状态和
  KV/前缀/请求指标）、活跃窗口数，以及并发超过 8 时的窗口范围和页码切换按钮。
- **采样设置**位于顶部卡片：显示温度（`0`–`2`，步进 `0.1`，默认 `0.7`）和按模型
  能力提供的思考模式。可切换思考的模型通过 `chat_template_kwargs.enable_thinking`
  在关闭/开启间切换（默认开启）；Muse/Glimmer 模型无法关闭思考，使用
  `reasoning_effort` 的 `low`/`medium`/`high`/`xhigh` 档位（默认 `low`）。
  修改会保存到控制台 UI 状态，并作用于后续新的 Chat 请求。
- **每个窗口**显示自身阶段（连接中/预填充/生成中/完成/已取消/失败）、当前解码
  tok/s、估算预填充 tok/s、TTFT、token 数和位于输入栏右侧的 `发送`/`停止` 按钮
  （`清空` 位于窗口右上角；顶部条也有清空、全部展开、全部收起）。
- **空窗口**最多显示 3 条可点击的短标签，来自内置的 24 组前端 HTML 基准题库
  （711 雨夜便利店、樱花站、体素宝塔、鹈鹕骑车、瓶中沧海、渔港等）；每次切换
  到对话页时，题目会随机抽取并分配到当前可见的各个窗口，窗口之间不重复。
  点击候选词会直接发送完整的单文件 HTML 提示词，无需再次确认或手动点发送。
- 请求使用 OpenAI 兼容的 `POST /v1/chat/completions` 流式接口
  （`stream: true`、`stream_options.include_usage=true`，以及 vLLM 扩展参数
  `return_token_ids=true`）。每个窗口的解码速度按流式 delta 中实际生成的
  token 数统计，因此在投机解码一个 chunk 含多个 token 时不会被低估；如果服务端
  不返回 `token_ids`，则回退为每个可见 delta 记 1 个 token。model 字段使用
  `SERVED_NAME`/路线显示名。`Enter` 聚焦/发送，`Ctrl+J` 换行，`Tab`/`Shift-Tab`
  或 `←`/`→` 切换窗口（编辑中 Tab 切到下一个输入框，非编辑时切当前窗口），
  `↑↓`/`PgUp/PgDn` 或滚轮滚动，`Esc` 退出输入，`X` 停止生成，`C` 清空当前窗口，
  `A`/`Z` 展开/收起全部可折叠块；`[` / `]` 在可折叠块间移动焦点，`Space` 或 `E`
  展开/折叠当前块，焦点块会高亮并在右侧显示 `▸`。
- **思考链**：`reasoning_content` / `reasoning` 增量和正文中的 `<think>…</think>`
  以折叠块显示，默认只展示最后 N 行（`系统 → 外观与界面 → 思考链默认预览行数`，默认 4 行），
  并提示 `… 前面还有 K 行`，流式生成时预览会持续显示最新几行；点击标题或预览即可展开/收起全部内容。
- **代码与 HTML**：```lang 围栏代码块和原始多行 HTML（`<html>`、`<div>`、`<script>` 等）
  折叠为小窗，显示类型、行数、大小和两行预览（仍在流式生成时显示最新两行）；点击标题展开。
  标题行右侧始终显示 `复制` 和 `保存` 按钮（折叠时也可用 `Y` 复制、`S` 保存：
  `复制` 通过终端 OSC 52 复制完整代码/HTML 内容，本地有剪贴板工具时也会回退使用；
  `保存` 会把内容写成 `.html`/`.svg`/按语言推断扩展名的本地文件，默认保存到
  `~/Downloads`（不存在时用 `~`，或环境变量 `LAUNCHER_CHAT_SAVE_DIR` 指定的目录），
  并提示保存路径）。普通 Markdown（标题、
  列表、引用、粗体、行内代码、链接）会做简单样式渲染。
- 速度数据：服务总体来自 `/metrics`，每个窗口来自流式 token 统计（服务端返回
  usage 时使用 usage）。需要用控制台默认开启的实时指标启动服务，顶部服务速度才有值。
- 监控发现运行中的服务及端口后对话即可用；没有服务时页面提供返回首页的按钮。
- 右上角的 `全屏` 按钮（或 `Ctrl+F`）会把对话页扩展为整个终端；点击 `退出全屏`、
  再按 `Ctrl+F` 或 `Esc` 返回普通工作区（输入状态按 `Esc` 先退出全屏，再按一次才退出输入）。
- 监控与对话始终跟随当前实例；在左侧实例区点击实例行或按 `F3`/`F4` 切换，
  不再有重复的顶部实例选择条。

### 实例详情

支持同机多实例并行，可在 6 卡机器上例如 2 卡跑 Qwen4、2 卡跑 Muse。实例不再是
“工作区”导航页：左下角实例区负责切换，顶部实例标签、侧栏 `实例管理` 标题或双击
实例行均可打开实例管理页。

- 左侧栏底部始终显示实例列表（运行/停止状态点、端口、GPU、模型）；`实例管理` 标题
  与下方具体实例行之间留有空行，突出它是可点击入口。单击实例行直接切换当前实例且
  不离开当前页面，双击实例行打开实例管理页，`+` 新建；更新和 JIT 缓存都在系统页
  （`9`，或 `0` 直达更新）。任意页面可用 `F3`/`F4` 循环切换实例。
- 每个实例拥有独立状态/日志目录 `<log-dir>/instances/<id>/`，元数据保存在控制台 UI
  状态同目录的 `launcher-instances.json`（可用 `LAUNCHER_INSTANCE_FILE` 覆盖）。
  `main` 主实例继续使用共享 `start-manager.state`，且不可删除。
- 精简后的详情页只展示当前实例：网关/API 卡片（对外模型名、端口、范围、本地/局域网
  OpenAI 端点、健康状态、PID、GPU 与可直接执行的 `curl` 示例）以及仅属于当前实例的
  资源卡片：只列出分配给该实例的 GPU（used/total/利用率）、该实例的 CPU 占用与
  RSS 内存、显存预算、已配置 KV 与磁盘 KV CPU 暂存，不再列出其他实例的 GPU 或整机内存。
- 键盘：`N` 新建（克隆当前配置并自动分配空闲端口/GPU），`R` 重命名，`D` 删除（确认），
  `T`/`P` 重启，`F` 刷新，`C` 对话，`M` 监控，`Q` 退出（确认）；启动与停止使用界面按钮。
  `F3`/`F4` 切换实例。
- 新建时自动克隆当前模型/Profile/设置；启动前会检查与运行中/启动中实例的端口和 GPU
  冲突；启动成功后自动绑定 JIT 缓存。
  实例端口保持唯一：启动时会把已有的重复端口整理为 `8000`、`8001`、`8002`…，新建
  实例继续按该规则取下一个空闲端口。
- 实例卡片还提供 **保存预设 / 载入预设 / 导入预设** 按钮。预设是用户自有的完整配置快照，默认保存在仓库之外的 `${XDG_CONFIG_HOME:-~/.config}/vllm-2080ti/instance-presets`（自定义 `LAUNCHER_UI_STATE` 时位于其同目录的 `instance-presets`；可用 `LAUNCHER_INSTANCE_PRESET_DIR` 覆盖）。快照包含模型与草稿路径、对外模型名、端口/范围/CORS 端点、GPU 拓扑、路线/Profile 字段，以及全局对话/工具/思考/前缀缓存默认设置。载入预设会应用到当前实例配置；如果实例正在运行，控制台会先确认，重启服务后才会使用新设置。导入 JSON 预设文件会按文件中的名称保存并立即载入。保存/载入与 `launcher.sh --instance-preset` / `--save-instance-preset` 使用同一套 JSON 格式和文件。

## 状态、启动与安全

- 控制台直接编辑共享的 `start-manager.state`（`launcher_state_version=2`），不保存私有
  配置副本。顶层拓扑使用 `GPU_DEVICES`、`DP_SIZE`、`TP_SIZE`、`PP_SIZE`；路线
  Profile 字段仅在用户显式修改后通过 `--set` 覆盖。
- 启动和停止仍由 `launcher.sh` 执行：控制台在后台线程中启动
  `launcher.sh --non-interactive …` 并把输出流到可滚动的启动日志弹窗（支持键盘、滚轮与
  拖动右侧滚动条）；停止时调用 Launcher 的 `stop_pid_file`。不会绕过 Docker 封装、启动
  smoke 测试或健康检查。
- 启动过程中取消（点击“取消启动”或按 `X`）会终止启动进程组，并仅清理本次启动新产生的
  PID/容器文件；之前已在运行的服务和启动日志会保留。
- 路径（`MODEL_DIR`、`PROFILE_DIR`、`TEMPLATE_DIR`、`LOG_DIR`、`STATE_FILE`、
  `RUNTIME_ROOT`）通过命令行/环境变量传递，不通过 `--set`；系统页可编辑的路径
  （`PROFILE_DIR`、`TEMPLATE_DIR`、`LOG_DIR`、`STATE_FILE`、`JIT_CACHE_DIR`）会保存为
  控制台覆写并导出给启动流程（`JIT_CACHE_DIR` 通过 `LAUNCHER_JIT_CACHE_DIR`）。
- 默认状态/日志位置保持不变，也可在系统页显式改到其他目录；控制台不需要向 git
  添加任何生成文件。
- 控制台专用元数据（`launcher-instances.json`、`jit-caches.json` 与实例状态/日志
  目录）位于 UI 状态/日志目录下，不纳入 git。
- 实例预设独立于仓库 Profile 和控制台实例元数据保存，不随仓库发布。预设目录通过
  `LAUNCHER_INSTANCE_PRESET_DIR` 与非交互 launcher 共享，默认位于用户配置目录。

## 验证

```bash
bash tests/standalone_tests/launcher_console.sh
bash tests/standalone_tests/launcher_instance_presets.sh
python3 tests/standalone_tests/test_launcher_console.py
bash tests/standalone_tests/launcher_cli_monitor.sh
python3 tests/standalone_tests/test_launcher_monitor.py
python3 tests/standalone_tests/launcher_interactive.py
bash tools/validate_profiles.sh
```

控制台测试覆盖：UI 基础能力（宽字符、输入解析、鼠标/滚轮/粘贴、文本编辑、颜色）、
11 套完整配色主题（含默认 `dark` 与纯 ANSI 16 色 `tty` 主题）、状态/Profile/模型/
拓扑辅助函数、对话 SSE 解析与取消/错误处理、
思考链/代码/HTML 折叠渲染、中英文页面快照、模型/Profile/设置/拓扑的鼠标与弹窗流程、
模型底座识别（NemoChonk、Muse/Qwen DFlash 草稿）、模型专属设置过滤与着色、多实例创建/
端口/切换/生命周期、用户实例预设保存/载入/导入与 CLI 往返、JIT 缓存绑定/复用/删除/清空、
update.sh 正式版/开发版渠道检查与归档/Git 更新/Release 说明与 UpdateManager 流式日志、启动自动检查与更新说明弹窗、
单焦点键盘层级导航、路径/文件设置共用的目录与文件浏览器、Profiles 目录层级与
“显示全部”切换、切换模型家族时清理残留模型专属参数、启动日志键盘/滚轮滚动与拖动滚动条、
启动中取消与进程组清理、可编辑且重启后保持的系统路径、系统 → 外观与界面偏好、
系统 → 帮助与关于页及滚动、全部测试组基准引擎/报告测试（可选温度、按模型思考档位、正文/
思考链分开统计、MAX_NUM_SEQS=1 跳过并发、并发每路平均图表、长文上下文上限/满上下文档位、
测试集勾选与警告、下方从左到右的 prefill/decode 柱状图）与性能测试工作区结果弹窗、
运行时镜像检测与控制台内构建确认/日志/取消流程、前缀缓存单一开关迁移、监控波形/槽位缓存、服务会话整体峰值与实时进行中请求行及 256 色主题映射、纯键盘流程
（含折叠块、消息弹窗导航与实例切换）、假 vLLM 服务下的实时监控与并发对话、
后台启动成功/失败/取消、正式版/开发版更新渠道选择与持久化及归档/Git 渠道更新，以及 PTY 下的
鼠标导航、语言切换、帮助、Ctrl+C 确认后干净退出，以及多终端尺寸下的监控布局检查。

## 相关文档

- [Launcher CLI 监控台](launcher-monitor.zh-CN.md)
- [交互式 Launcher（经典菜单）](interactive-launch.zh-CN.md)
- [非交互启动说明](non-interactive-launch.zh-CN.md)
