# 分支策略

## 稳定分支

`main` 是只由维护者控制的发布分支。普通贡献统一提交到 `dev`。release、hotfix 和
backport PR 由维护者在完成检查和审核后合入 `main`。`main` 禁止删除和强制更新。

## 开发分支

`dev` 是普通贡献的集成分支。贡献者从自己的功能分支发起 PR。贡献者变更仍必须经过
PR、维护者审核、CODEOWNERS 审核和质量检查。维护者在重置或重建集成分支时可以删除或
强制更新 `dev`。

## 晋级

发布 PR 必须记录验证范围和质量证据，完成后才能修改 `main`。直接进入 `main` 的 hotfix
必须同步回 `dev`。

## 分支清理

PR 合并后，GitHub 可以立即删除来源分支。24 小时缓冲只适用于每小时运行的
**Clean up integrated branches** 工作流，用于清理本仓库的遗留分支。

定时任务只检查 `feat/`、`feature/`、`fix/`、`perf/`、`profiles/`、`chore/`、
`docs/`、`test/`、`ci/`、`refactor/` 和 `hotfix/`。分支与 `dev` 持平或是其祖先
（领先提交数为零）、GitHub 确认分支至少 24 小时没有活动，且没有开放 PR 将其
用作来源或目标时，才会删除。从旧提交新建分支也会重新计时。若 squash 合并后
仍有独立提交，定时任务会保留该分支。

受保护分支、默认分支、`main`、`dev` 和 `release/` 等其他命名空间均不参与定时
清理。要额外保留长期分支，在仓库 Actions 变量 `BRANCH_CLEANUP_KEEP` 中填写完整
分支名，用空白分隔。在 `main` 上手动运行默认只预览，运行摘要会记录分支名和 SHA。
