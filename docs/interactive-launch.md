# Interactive Launcher

Run `./launcher.sh` from the repository root. Interactive TTY runs open the
mouse-aware bilingual [Launcher console](launcher-console.md) by default; the
console keeps the current runtime configuration in the same local state file
and applies profiles as editable presets. Use `./launcher.sh --classic` (or
`LAUNCHER_CLASSIC=1`) to open the classic numbered menu described below, and
`./launcher.sh --console` to force the console.

## Classic main menu

1. Choose target model weights and the optional DFlash draft checkpoint.
2. Apply a profile, select a chat template, and edit runtime parameters.
3. Select GPU devices, choose the DP size (default 1), then choose the TP/PP topology for each DP replica. The launcher checks peer access and shows the rank layout. The selected GPU count must equal `DP × TP × PP`; for four GPUs, DP1 allows TP1×PP4, TP2×PP2 or TP4×PP1, while DP2 allows only TP1×PP2 or TP2×PP1. DP4 uses TP1×PP1.
4. Open the runtime policy menu. Cross-model runtime policy uses explicit axes: `SAFETY_DIAGNOSTICS`, `GRAPH_POLICY`, and `LIVE_METRICS` (on by default). The Qwen4 MoE (`qwen4_moe`) runtime submenu shows `QWEN4_SM75_TUNING`, `QWEN4_HC_SP`, the Qwen4 MoE-only opt-in `QWEN4_QSA_INDEXER_DECODE_WMMA` (`0` by default), and `QWEN4_SM75_DEFAULT_KV_SCALES`; Qwen4/Qwen3.8-Flash-Next (`qwen4`) only shows the calibrated FP8 KV scales item. On a tuning-eligible route enabling `QWEN4_QSA_INDEXER_DECODE_WMMA` automatically sets `QWEN4_SM75_TUNING=1`, and setting `QWEN4_SM75_TUNING=0` automatically disables it; on an ineligible route the Launcher disables WMMA and keeps the Triton fallback rather than failing launch. The WMMA opt-in only takes effect when `QWEN4_SM75_TUNING` resolves on; otherwise (for example with a direct `VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1` setting) the runtime keeps the Triton fallback. On SM75 the Launcher forwards `VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1` unless explicitly overridden, while non-Qwen4 models reject `QWEN4_QSA_INDEXER_DECODE_WMMA=1`. HC-SP is PP1-only and forcing it on TP2×PP2 or any PP>1 route fails fast before launch because the runtime rejects `--enable-hc-sp` when PP!=1; the calibrated FP8 KV default can be turned off there or with `--set QWEN4_SM75_DEFAULT_KV_SCALES=0`. Legacy `MODE` (`fast`, `normal`, `safe`, `aggressive`) is still accepted as a compatibility preset and is mapped onto the explicit fields; explicit fields win. `VLLM_AGGRESSIVE_ALLOWLIST` was removed and is an error if present.
5. Set the API port.
6. Choose `local only` or `local + LAN`. LAN mode enables browser CORS and Private Network Access preflights by default.
7. Open help.
8. Start the service. The launcher waits for `/health`, sends a smoke request, and prints the API address and log path.
9. Stop a service recorded by the launcher.
- Press `M` to open the read-only CLI monitor for running routes. See the [Launcher CLI monitor guide](launcher-monitor.md).

The profile manager separates route fields from deployment settings. Profiles provide model family, weight type, KV precision, context, batching and speculative decoding. GPU selection, DP/TP/PP topology, ports, model paths, templates, reasoning defaults and service scope stay in the launcher.

## Runtime parameters

The profile manager can edit chat template, reasoning, repetition penalty (off by default), tool calling, prefix caching, PLE placement, speculative decoding, GPU memory budget and advanced runtime variables. PLE placement accepts `auto`, `ram`, or `ssd`. Qwen4 defaults to `auto`. Qwen Flash Next defaults to `ssd`.

In supported standard-image routes, open **Reasoning defaults → Thinking history** to choose
[which prior thoughts to keep](non-interactive-launch.md#thinking-history).
Qwen4 MoE and Muse-Glimmer default to Disabled. Qwen3.6, Qwen3.8, Flash Next,
Inkling 2 and DeepSeek V4.1 default to Native. NemoChonk uses a separate image without this control.
Disabled (`off`) filters prior reasoning fields while preserving tool records.
Current-turn reasoning and prefix caching remain available. See the
[continuous tool-call measurements](thinking-history-prefix-cache.md).

NemoChonk uses the nightly image selected by `./build.sh --with-nemochonk`. The default image remains selected for other model families. Set `VLLM_NEMO_DOCKER_IMAGE` when testing a custom NemoChonk image.

## Useful commands

Preview a route without starting the service.

```bash
./launcher.sh --print-config
```

Start a route without entering the menu.

```bash
./launcher.sh \
  --model-dir /path/to/model \
  --profile qwen38-27b/int4_w4a16/2x16G/tp2/mtp3-fp8kv-1x262K-text-only.env \
  --gpu-devices 0,1 --tp-size 2 --pp-size 1 --graph-policy default
```

The [non-interactive launch guide](non-interactive-launch.md) covers automation, LAN access, disk KV settings and experimental host-memory options.

Open the monitor without entering the menu:

```bash
./launcher.sh --monitor
```

Open the full-screen console directly (forwarding arguments after `--console`):

```bash
./launcher.sh --console --lang zh --page chat
```

Launcher enables live metrics by default (`LIVE_METRICS=1`, which exposes `/metrics`);
set `LIVE_METRICS=0` (or the deprecated `DISABLE_LOG_STATS=1`) to pass
`--disable-log-stats`. The monitor reads `/metrics` when it is enabled and shows a
reminder when statistics are disabled. `--mode` remains as a deprecated compatibility
preset; legacy `MODE` values are mapped onto the explicit fields and explicit fields win.
