# <img src="../../../docs/assets/meta-mark.svg" width="20" height="20" alt="" /> Muse-Glimmer 1.5 30B NVFP4 · 2 × T10

语言 · [English](README.md) | 简体中文

[返回 2 × T10 Profile](../README.zh-CN.md)

官方 NVFP4 权重在两张 16 GiB Tesla T10 上用 TP2 运行，使用基于 vLLM 0.34.0 的 0.3.7 镜像。三个档都支持图文输入，DFlash2 每步最多提议 7 个 token，解码使用 CUDA Graph。草稿端使用 FP16 KV。目标端 NVFP4 KV 在 SM75 Triton attention 中使用打包的 E2M1 值，每 16 个值配一个 E4M3 缩放因子。 [模型卡](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [DFlash2 草稿](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)

显存 KV 预算为每卡 1,408 MiB。上下文上限含输入与生成。启动容量按实际分配的 KV 池统计，吞吐按表中的请求长度实测。

| Profile | Prefill token 预算 | 启动 KV token | 并发 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| [NVFP4 KV · 1 × 600,000](dflash7-nvfp4kv-1x600K-text-image.env) | 2,048 | 665,786 | 1 | 754 / 160.6 | 447 / 127.2 |
| [NVFP4 KV · 2 × 260,000](dflash7-nvfp4kv-2x260K-text-image.env) | 4,096 | 547,307 | 2 | 710 / 304.3 | 434 / 197.6 |
| [FP8 KV · 1 × 320,000](dflash7-fp8kv-1x320K-text-image.env) | 2,048 | 383,988 | 1 | 1,031 / 160.6 | 972 / 161.7 |

测速关闭前缀缓存，使用独立前缀和合成续写，单位为 tok/s。单路 4K/128 取三次中位数，32K/512 取一次长测。并发档取三次中位数。并发 prefill 统计所有请求收到首个 token 前的总输入吞吐，并发 decode 统计共同解码区间的总输出吞吐。区间两端各裁去 10%，每端最多 250 ms。所有正式测速请求都生成了预期 token 序列，此负载的草稿 token 接受率为 100%。

### 早期同条件对照

单路权重对照使用同一个 0.3.7 镜像、FP8 KV、131,072 上下文、2,048 prefill token 预算和 DFlash2/7，分别使用各自的官方草稿。

| 权重 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: |
| NVFP4 | 1,040 / 160.3 | 983 / 163.6 |
| Fractional INT4 | 1,211 / 167.0 | 1,133 / 168.7 |

两个 FP8 KV 配置和两个 NVFP4 KV 档都在 Muse Glimmer 推理解析器下通过算术、Python 和图文检查。双路档并发识别了两张不同图片。320K 和 600K 档都从 62,838 token 的输入里找回了指定标记。600K 档的流式检查也只在回答字段返回了最终答案。打包词嵌入加载基于 finty1k0 对 vLLM 2080 Ti Definitive Edition 的贡献。 [PR #318](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/318)

### 启动示例

在仓库根目录执行 `./build.sh`。将下面的路径和 GPU 编号换成本机设置，检查配置后去掉 `--print-config` 启动。

```bash
./launcher.sh --profile 2xT10/muse-glimmer-1.5-30b-nvfp4/dflash7-fp8kv-1x320K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1 --tp-size 2 --mode fast --print-config
```
