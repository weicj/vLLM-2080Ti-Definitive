# 运行时质量门禁

运行时改动分两阶段合并。`dev` 可以接收边界明确的实验实现。`main` 和推荐 Profile 必须
具备正确性、资源安全、性能和真实任务质量证据。

## 必须提供的证据

PR 必须说明 baseline 和 candidate、完整运行环境、硬件拓扑、模型、checkpoint、权重和
KV 精度、MTP 或投机参数、上下文、并发、命令、重复结果和已知限制。

正确性要覆盖受影响的路线和 fallback。容量检查要包含启动和显存行为。性能声明必须在相同
环境下比较 baseline 和 candidate，并报告重复运行结果。量化和投机改动在适用时要补充真实
任务质量检查。

## 晋级状态

- `experimental` 可以进入 `dev`，并放在 `experimental/` Profile 目录中且设置 `EXPERIMENTAL=1`。
- `validated` 需要完整的容量、吞吐、正确性和质量证据。
- `supported` 和推荐路线需要维护者审核，并同步英文和简体中文文档。

benchmark 日志和模型文件放在仓库外，在 PR 中链接保留的 artifact。
