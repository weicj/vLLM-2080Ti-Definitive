# Launcher 控制台

Launcher 控制台是全屏、支持鼠标的交互式 Launcher。它与经典数字菜单、
`./launcher.sh --print-config` 和非交互启动共用同一份状态文件、Profile 与启动路径，
因此在控制台里做的修改会同步到所有入口。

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
`--ui-state`、`--color auto|always|never` 和
`--page home|models|profiles|topology|settings|monitor|chat`。环境变量覆盖：
`LAUNCHER_UI_LANG=en|zh`、`LAUNCHER_UI_STATE=<json>`、
`LAUNCHER_CONSOLE_PYTHON=<python>`、`LAUNCHER_CLASSIC=1`。

控制台只使用 Python 标准库，项目 `.venv` 或系统 Python 3 都能运行；非 UTF-8 终端
会回退到 ASCII 字符。终端至少需要 `72 × 18` 个字符单元格。

## 交互方式

- **鼠标**：点击侧边栏页面、卡片、按钮、标签、列表行、筛选框和对话窗口；滚轮可滚动
  列表、预览、监控样本、帮助与对话消息。双击模型目录直接使用、双击普通目录进入、
  双击 Profile 直接应用。所有快捷键都有对应鼠标操作。
- **键盘**：`1`–`7` 或 `Tab` / `Shift-Tab` 切换页面；`L` 中英文切换；`T` 切换配色
  （`aurora`、`mint`、`ember`）；`?` 或 `F1` 打开帮助；`Ctrl+C` 随时退出；`Esc`
  退出输入框或关闭弹窗；非输入状态下 `q` 退出。
- **编辑**：`Enter` 确认/发送；`Esc` 取消/退出输入；`Ctrl+U` 清空输入；对话中
  `Ctrl+J` 换行；所有输入框支持 UTF-8 中文和括号粘贴。
- **弹窗**：输入、选项、确认、消息和启动日志弹窗都会压暗背景页面，鼠标与键盘均可操作。

界面语言依次取已保存偏好、`LAUNCHER_UI_LANG`、系统 locale（`auto`）。语言、主题、
思考链预览行数、对话偏好、最近模型目录和启动后自动打开对话等设置保存在
`~/.config/vllm-2080ti/launcher-console.json`（或 `$XDG_CONFIG_HOME` 下）。

## 页面说明

### 首页

显示启动就绪状态、运行服务和启动按钮，并提供可点击的配置摘要（目标/草稿模型、
Profile、拓扑、运行参数）。

- `S` 启动服务，`X` 停止服务，`C` 打开对话，`M` 打开监控。
- 方向键移动当前选中按钮，`Enter` 或 `Space` 触发。
- 服务正在运行时启动会先确认，然后在后台停止旧服务并启动新服务。
- 启动在后台线程中执行 `launcher.sh --non-interactive`，日志弹窗实时显示输出。
  按 `Esc` 收起弹窗但启动继续；首页按钮可再次打开。成功后会通过现有监控桥发现
  服务，并可直接切到对话页。
- 启动要求有效的目标模型目录以及 GPU/DP/TP/PP 拓扑；缺失时会弹出提示并提供前往
  对应页面的快捷按钮。
- **实时指标**（`DISABLE_LOG_STATS=0`）：控制台默认开启，便于监控与对话统计速度。
  如需保持已验证的性能路线不变（`DISABLE_LOG_STATS=1`），可在首页、设置或外观中关闭。

### 模型浏览器

只读检查点浏览器，替代手输长路径。

- 默认从当前目标/草稿模型所在上级、`run-logs/model-*-history` 或常见的
  `~/models` / `workspace/models` 打开。
- 支持面包屑、`Up`、`Home`、`Models root`、`Recent`、手动输入路径弹窗和实时筛选；
  `Target`/`Draft` 切换正在编辑的目标或草稿。
- 列出检测到 `config.json` 或 `.gguf` 的目录，并显示识别出的模型家族/量化；
  预览栏展示架构、原生上下文、检查点/GGUF 文件信息。
- `Enter` 进入目录（详情按钮可应用模型）；工具栏 `Use this folder`、详情
  `Use as target` / `Use as draft` 应用当前模型。双击模型直接使用，双击普通目录进入。
- 选择目标模型会更新 `MODEL_DIR`、`SERVED_NAME`、`MODEL_FAMILY`、`QUANTIZATION`，
  开启“自动应用匹配的配置”时会自动套用最匹配的 Profile。
- 模型识别与 Launcher 的家族/量化规则保持一致，并且浏览器只读；真正启动前仍由
  Launcher 完成全部校验。

### Profile 浏览器

按当前模型家族和量化方式筛选路线 Profile。

- 搜索筛选（`/` 或点击）、`M` 切换“仅看匹配”/全部配置、`↑↓` 选择、`Enter`
  或双击应用、滚轮滚动预览。
- 显示路线字段、拓扑提示、匹配分数和当前激活状态。
- `Save current as profile…` 会把当前配置以符合 schema 的 `.env` 保存到
  `<profile-dir>/<family>/user/`（必需字段自动补安全默认值）并设为当前配置。
  `Clear profile` 会移除 Profile 负责的字段，同时保留 Launcher 级设置和显式编辑的值。

### 并行拓扑

使用合并进来的 DP 布局能力选择 GPU 与并行方式。

- 在 Compute GPUs 列表中勾选 GPU，或用 `M` 手动编辑 `GPU_DEVICES`；`R` 从
  `nvidia-smi` 刷新。
- 选择 `DP`（所选 GPU 数的合法因数）以及匹配的 `TP × PP` 布局，始终强制
  `DP × TP × PP = 所选 GPU 数`。`D` 切换 DP，`P` 切换 TP/PP，方向键也可切换。
- Rank 布局卡片输出与 `launcher.sh` 的 `format_tp_rank_groups` 相同的从 0 开始的
  DP/PP/TP 分组。
- `拓扑推荐` 调用 `tools/recommend_gpu_topology.py`（`O`），在结果有效时采用推荐
  GPU 顺序；探测不可用时保留当前顺序并提示。
- 没有 `nvidia-smi` 时，`GPU_DEVICES` 中已有设备仍可勾选，也可以手动输入设备编号。

### 设置

分类浏览、点击即编辑：

- **运行**：MODE、端口、对外模型名、服务范围、模型变体、量化方式、上下文、GPU 显存
  比例、最大并发序列、最大批处理 token、长 prefill token 阈值，以及激活引导（开关、
  向量文件/JSON、采集前缀）。
- **KV 与投机解码**：KV 精度（含 `nvfp4`、`fp8_ds_mla`、`nvfp4_ds_mla`、TurboQuant
  与 int4/int8 变体）、KV 容量/布局、解码上下文并行度、前缀缓存、消息类型
  （`text-only` / `text+image`）、YaRN、投机方式（`none`/`mtp`/`dflash`/`dflash2`/
  `dspark`）/token 数、草稿模型路径（打开草稿模型浏览器）、草稿采样方式、Qwen4
  TP2×PP2 布局与 PP 层切分（校验合计 40）、循环式 Qwen4 及适配器、Qwen4 MoE
  Top-K/校准、Muse 与 NemoChonk 并行层切分（校验合计 52 / 4 段合计 40）、
  NemoChonk KV 显存预算、多模态处理器参数。
- **对话与工具**：chat template 预设、reasoning 模式/解析器、自动工具选择、工具解析器、
  prompt token 明细。
- **服务**：启动超时、跳过 smoke 测试、eager/异步调度、超长上下文、Profile/模板目录、
  磁盘 KV 缓存目录与 CPU 暂存字节数。
- **外观**：语言、主题、思考链预览行数、自动匹配配置、启动后自动打开对话、实时指标
  （`DISABLE_LOG_STATS`）。
- **全部参数**：列出当前状态/Profile 中的所有键，布尔项直接切换，其余按文本编辑。
- 开关立即生效；选项弹出窗口（带“自定义…”可输入自由值）；整数/小数输入会先校验；
  每次修改立即写入共享的 Launcher 状态文件；路径通过参数/环境变量传给启动流程，
  其它启动器参数（包括状态/Profile 中出现的 `ACTIVATION_STEERING_*`、`QWEN4_*`
  等新版参数）通过 `--set` 传入非交互启动。

### 监控

控制台监控复用 `MonitorController`（与独立监控台相同的 `/metrics` 与日志回退），
并增加鼠标交互：

- 路线标签、大号解码/预填充数字、状态脉冲、请求/KV/前缀/延迟指标、60 秒
  prefill/decode sparkline、KV/前缀进度条、最新优先的速度样本和引擎/日志详情。
- `←`/`→` 切换路线，`Space`/`F` 冻结/继续，`R` 刷新，支持点击和滚轮。冻结时保留
  最后画面并暂停轮询。
- 指标缺失时显示 `METRICS OFF` / `STATS OFF` 提示，并在可用时回退到日志统计；
  `--monitor` 和 `--monitor-once` 保持兼容。

### 对话

面向 Launcher 并发数的多窗口 chatbot。

- 窗口数量跟随当前 Profile/状态中的 `MAX_NUM_SEQS`（限制在 1–12，可在设置/运行或
  Profile 中修改）。每个窗口拥有独立历史、输入缓冲、折叠状态、滚动位置与速度统计。
- **顶部条**显示来自 `/metrics` 的服务总体 prefill/decode 速度（含实时/冻结状态和
  KV/前缀/请求指标）、活跃窗口数，以及每个窗口的标签条：各自显示解码（`↓`）和
  预填充（`↑`）速度。
- **每个窗口**显示自身阶段（连接中/预填充/生成中/完成/已取消/失败）、当前解码
  tok/s、估算预填充 tok/s、TTFT、token 数和 `发送`/`停止` 按钮（宽窗口显示清空；
  顶部条也有清空、全部展开、全部收起）。
- 请求使用 OpenAI 兼容的 `POST /v1/chat/completions` 流式接口
  （`stream: true`、`stream_options.include_usage=true`），model 字段使用
  `SERVED_NAME`/路线显示名。`Enter` 发送，`Ctrl+J` 换行，`Tab`/`Shift-Tab` 切换窗口，
  `PgUp/PgDn` 或滚轮滚动，`Esc` 退出输入，`C` 清空当前窗口，`A`/`Z` 展开/收起全部
  可折叠块。
- **思考链**：`reasoning_content` / `reasoning` 增量和正文中的 `<think>…</think>`
  以折叠块显示，默认只展示前 N 行（`外观 → 思考链默认预览行数`，默认 4 行），并提示
  `… 还有 K 行`；点击标题或预览即可展开/收起全部内容。
- **代码与 HTML**：```lang 围栏代码块和原始多行 HTML（`<html>`、`<div>`、`<script>` 等）
  折叠为小窗，显示类型、行数、大小和两行预览；点击标题展开。普通 Markdown（标题、
  列表、引用、粗体、行内代码、链接）会做简单样式渲染。
- 速度数据：服务总体来自 `/metrics`，每个窗口来自流式 token 统计（服务端返回
  usage 时使用 usage）。需要用控制台默认开启的实时指标启动服务，顶部服务速度才有值。
- 监控发现运行中的服务及端口后对话即可用；没有服务时页面提供返回首页的按钮。

## 状态、启动与安全

- 控制台直接编辑共享的 `start-manager.state`（`launcher_state_version=2`），不保存私有
  配置副本。顶层拓扑使用 `GPU_DEVICES`、`DP_SIZE`、`TP_SIZE`、`PP_SIZE`；路线
  Profile 字段仅在用户显式修改后通过 `--set` 覆盖。
- 启动和停止仍由 `launcher.sh` 执行：控制台在后台线程中启动
  `launcher.sh --non-interactive …` 并把输出流到启动日志弹窗；停止时调用 Launcher 的
  `stop_pid_file`。不会绕过 Docker 封装、启动 smoke 测试或健康检查。
- 路径（`MODEL_DIR`、`PROFILE_DIR`、`TEMPLATE_DIR`、`LOG_DIR`、`STATE_FILE`、
  `RUNTIME_ROOT`）通过命令行/环境变量传递，不通过 `--set`。
- 本地状态和日志保持原有位置，控制台不需要向 git 添加任何生成文件。

## 验证

```bash
bash tests/standalone_tests/launcher_console.sh
python3 tests/standalone_tests/test_launcher_console.py
bash tests/standalone_tests/launcher_cli_monitor.sh
python3 tests/standalone_tests/test_launcher_monitor.py
python3 tests/standalone_tests/launcher_interactive.py
bash tools/validate_profiles.sh
```

控制台测试覆盖：UI 基础能力（宽字符、输入解析、鼠标/滚轮/粘贴、文本编辑、颜色）、
状态/Profile/模型/拓扑辅助函数、对话 SSE 解析与取消/错误处理、思考链/代码/HTML
折叠渲染、中英文页面快照、模型/Profile/设置/拓扑的鼠标与弹窗流程、假 vLLM 服务下的
实时监控与并发对话、后台启动成功/失败，以及 PTY 下的鼠标导航、语言切换、帮助和
Ctrl+C 干净退出。

## 相关文档

- [Launcher CLI 监控台](launcher-monitor.zh-CN.md)
- [交互式 Launcher（经典菜单）](interactive-launch.zh-CN.md)
- [非交互启动说明](non-interactive-launch.zh-CN.md)
