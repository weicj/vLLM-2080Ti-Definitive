# 排查 Qwen4 工具调用中的思考复读

[English](qwen4-repetition.md) · [Issue #451](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/451)

很长的思考也可能以正确的工具调用结束。排查时同时看**尾段是否重复、任务是否有结果**。
如果客户端提前断开，请把结束原因记为未知。仅凭总体前缀缓存命中率高，无法定位缓存故障。

## 限制单次请求

在 v0.3.10（vLLM 0.34.0）上，可以先在少量 Agent 请求的
`POST /v1/chat/completions` JSON 请求体中加入以下字段。输出上限需给答案或工具参数留出空间。

```json
{
  "max_tokens": 4096,
  "repetition_detection": {
    "min_pattern_size": 3,
    "max_pattern_size": 32,
    "min_count": 8
  }
}
```

使用 OpenAI Python SDK 时，正常传入 `max_tokens`，把 `repetition_detection` 放进
`extra_body`。请确认适配器确实透传了这个字段。这是 vLLM 的请求参数，无需改动启动器或 Profile。

检测器检查新生成的 token ID，寻找连续重复 8 次、每段长 3–32 个 token 的模式。
检查范围包括思考、正文和工具参数。间歇变化的复读可能漏检，合法的重复代码和表格也可能误停。
截断不会自动补全答案。收到 `finish_reason="repetition"` 或
`stop_reason="repetition_detected"` 时，按本轮未完成处理。也要处理 `length` 和流中断。
不要执行残缺的工具调用。重试前确认之前的操作是否已经生效，从最后一个正常回合恢复，
限制重试次数，尝试 `reasoning_effort="low"`，避免把失败的思考段写回历史。

## 运行合成对照

使用已开启 Qwen4 思考解析、工具解析和自动工具选择的本地服务，确保上下文能容纳输入和输出上限。
将 `MODEL` 设为 `/v1/models` 返回的服务名。脚本仅依赖 Python 3 标准库。

```bash
python3 tools/probe_qwen4_repetition.py --model "$MODEL" --max-tokens 1024
python3 tools/probe_qwen4_repetition.py --model "$MODEL" --max-tokens 1024 --history-repeats 80
```

默认地址为 `http://127.0.0.1:8000/v1`，可用 `--base-url` 指定其他地址。
两个合成任务的历史都以四条 grep 结果结束，要求模型调用一次 `write`，提交正确的决策编号和负责人。
脚本不执行任何工具。第二条命令在历史思考中逐轮增加报告里的重复短语，用于压力测试。
对比输入 token 数可以检查模板是否保留了这些历史内容。

每条命令输出八行 JSON。两个任务先并发执行，再复用原来的种子和缓存盐值回放。
开启检测器后换一个新盐值，重复上述过程。用 `cached_tokens` 确认实际复用情况，缺失表示未知。
固定种子仍无法保证并发解码每次相同。

- 对比 `expected_write`、`done`、结束原因、停止原因及输出 token 数。
  `grep_calls` 用于区分继续搜索和没有工具调用。
  `hmm` 忽略大小写，`suffix50_count` 统计思考末尾 50 个字符在思考全文中的非重叠出现次数，包含末尾本身。
- 每次只改一个变量。先分别尝试 `--effort low`、`--concurrency 1`，再用
  `--set DISABLE_PREFIX_CACHING=1` 重启服务，或换用对应的非投机解码路线。
  更换种子重复测试，保持模型、KV 精度及输入一致。
- 仅做阳性对照时，把原来的输出上限参数换成 `--force-token-id 85152 --max-tokens 128`。
  先通过 `/tokenize` 确认该 ID 对应单个普通 token（测试分词器中的 ` Hmm`）。
  该选项强制复读，预期关闭检测时生成 128 个 token，开启后生成 24 个（每组 3 个，共 8 组）。
  阳性对照与预期不符或流未完整结束时，脚本返回非零退出码。普通测试退出码为零仍需检查结果。

### 用较短的输出上限复现仅有思考的回合

开启前缀缓存时，以下测试在首轮和回放中均复现了只返回思考的现象。此前的助手消息中
包含重复短语，未强制生成任何 token。

```bash
python3 tools/probe_qwen4_repetition.py --model "$MODEL" --max-tokens 512 \
  --history-repeats 175 --seed 822 --effort high
```

| Teal 任务（种子 823） | 缓存命中 token 数，首轮 / 回放 | 每轮输出 token 数 | Hmm 次数 | 结束原因 | 工具调用数 |
| --- | --- | ---: | ---: | --- | ---: |
| 默认 | 0 / 4,608 | 512 | 256 | length | 0 |
| 开启检测 | 0 / 4,608 | 49 | 25 | repetition | 0 |

换用 `--history-repeats 0` 后，同一个 Teal 任务 4 次都返回了正确的写入调用。
另一个任务有两次达到长度上限但没有复读，因此不能只看输出长度判断复读。

测试服务用 `--set DISABLE_PREFIX_CACHING=1` 关闭前缀缓存。固定两个种子，
对比在历史思考中加入和移除重复短语的结果。

```bash
for repeats in 175 0; do
  python3 tools/probe_qwen4_repetition.py --model "$MODEL" --max-tokens 512 \
    --history-repeats "$repeats" --seed 816 --effort low
done
```

加入重复历史后，Teal 任务（种子 817）在不限制输出词表的情况下，首轮与回放都只返回了思考。
关闭检测时，输出达到 512 个 token，`Hmm` 出现 256 次。开启检测后，输出在 49 个 token
时截断，`Hmm` 出现 25 次。两种情况都没有写入。移除注入的重复短语后，两个任务在两种
检测设置下共 8 次都返回了正确的写入调用。

这是合成压力用例，输出上限会影响结果。另一次使用 1,024 个 token 上限的测试中，
种子 817 生成了 423 次 `Hmm`，仍在 896 个 token 后返回正确的写入调用。
提前截断可以节省计算，也可能丢失最终答案。仅降低思考强度仍有可能复读。

测试使用 v0.3.10、两张 16 GB Tesla T10、TP2、Qwen4-35B-A3B NVFP4（RadixArk）、
DFlash2（7 个草稿 token）、校准的 FP8 KV、32,768 token 上下文和双并发。
这些结果无法确定原始 2080 Ti 私有会话的故障原因。

## 反馈信息

对外仅分享审查过的统计数据、实际发出的采样字段、客户端超时设置、版本、硬件、模型修订号、
缓存配置及可用的草稿接受率。请勿上传私有输入、输出、工具参数、密钥或原始请求日志。
