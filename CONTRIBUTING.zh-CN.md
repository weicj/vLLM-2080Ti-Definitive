# 贡献指南

本仓库是面向 SM75/Turing serving 的上游 vLLM fork。贡献必须保留上游 vLLM
许可证和署名，并保留 vLLM 2080 Ti Definitive Edition 的项目身份。

## 分支流程

- `main` 只由仓库维护者修改。普通贡献者不能向 `main` push，也不能把普通功能 PR 指向 `main`。
- 普通贡献 PR 统一指向 `dev`。
- 维护者通过 release、hotfix 或 backport PR，把已经验证的内容从 `dev` 提升到 `main`。
- 功能分支从最新目标分支创建，建议使用 `feat/<topic>`、`fix/<topic>`、`perf/<topic>`、`docs/<topic>` 或 `chore/<topic>` 命名。
- PR 合并后删除临时分支。一个 PR 只处理一个逻辑主题。

## 质量验证

涉及 runtime、kernel、launcher、scheduler、CUDA Graph、KV cache、量化、投机解码、
Prefix Cache、并行拓扑或 Profile 的改动，在合并前必须提供质量证据。

运行时 PR 必须提供：

- 正确性或回归测试结果
- 目标硬件 smoke 结果
- 相同环境下的 baseline 和 candidate 对比
- 容量和显存行为
- 重复性能结果、运行次数和中位数或等价统计
- 可能影响输出质量或投机接受率时的真实任务质量结果
- 已知限制和 fallback 行为

证据必须说明 commit 或镜像、硬件和拓扑、模型和 checkpoint、权重精度、KV 精度、
MTP 或投机参数、上下文、并发、命令和结果。只有合成吞吐数据不能让路线晋级。

证据不完整时，改动可以作为实验实现进入 `dev`，但必须明确边界。实验 Profile 放在对应
`experimental/` 目录并设置 `EXPERIMENTAL=1`。在容量、吞吐、正确性和质量证据完整前，
不能进入 `main`，不能成为推荐 Profile，也不能写成 `validated`。

## 必须执行的检查

根据改动范围执行：

```bash
bash -n build.sh launcher.sh tools/validate_profiles.sh
bash tools/validate_profiles.sh
python3 -m py_compile <changed-python-files>
git diff --check
```

Launcher 和 Profile 改动还要执行对应 schema 检查和 `launcher.sh --print-config`。运行时 kernel
或 graph policy 改动必须提供真实 benchmark 或 smoke 结果。

## Profile 和文档

- Profile 只保存路线参数。
- 全局服务设置放在 launcher 或实例配置中。
- 已发布路线以 Profile README 为事实来源。
- 英文和简体中文文档必须保持一致。
- benchmark 声明必须保留模型、精度、MTP、上下文、硬件和测试方法。

## 仓库清洁

禁止提交模型权重、日志、缓存、运行输出、临时 workspace 状态和生成的 native 产物。大型
benchmark 产物放在仓库外，并在 PR 中提供链接。

## 版本和发布

工作流根据 `main` 上的 `VERSION` 自动将补丁号加一，并更新
[开发版本](docs/development/versioning.zh-CN.md)。`-devN` 统计 `main..dev` 的
全部提交，包括自动回写提交。版本变更由工作流和发布维护者负责。

发布时要同步更新 `VERSION`、`PROJECT_RELEASE.env`、两个 README 和 `CHANGELOG.md` 顶部条目。
Git tag 和 GitHub Release 是两个独立动作。

## Commit message

标题使用简洁的动作描述。仓库常见前缀包括 `fix:`、`feat:`、`perf:`、`docs:`、`chore:`、
`profiles:` 和 `release:`。非简单机械改动要补充正文，说明原因、边界以及实际执行的验证。
