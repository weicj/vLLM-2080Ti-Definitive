# 开发版本规则

`dev` 读取 `main` 的 `VERSION`，将补丁号加一，再加上 `-devN`。
正式版 `0.3.10` 和 `0.3.10-post1` 都对应 `0.3.11-devN`。
正式版升至 `0.3.11` 后，开发版自动切换到 `0.3.12-devN`。

`N` 统计 `dev` 可达但 `main` 不可达的全部提交，包括合并提交和版本回写本身。
一次 squash 合并加一次回写通常增加 2。如果从 `main` 当前提交重建 `dev`，
首次回写得到 `dev1`。正式发布或分支重置后，计数可能变小。

## 自动更新

推送到 `dev` 时会运行 **Sync development version**。`main` 更新后也会请求在
`dev` 上运行。贡献者无需修改版本元数据。工作流会短暂等待，尽量将连续变更
合并为一次回写，同一提交更新 `VERSION` 和两个 README 的开发版链接。
推送前会校验版本距离，若远端 `dev` 已变化就丢弃本次候选提交。
版本和链接均一致时不会产生新提交。

只有在 `dev` 上运行的同步任务会使用 `dev-version` 环境中的
`DEV_VERSION_SSH_KEY` 推送。该环境应保持仅允许 `dev` 分支使用。
`dev` 规则集中的例外适用于仓库内**所有可写 Deploy Key**，新增密钥前应复核权限。

运行中断后可在 `dev` 上手动触发工作流。在具有完整历史的克隆中，用以下命令核对线上版本。

```bash
git fetch origin main dev
git rev-list --count origin/main..origin/dev
git show origin/dev:VERSION
```

在与远端同步且干净的 `dev` 工作区中，运行 `bash tools/validate_dev_version.sh`
可同时验证开发版本前缀和提交距离。

## 正式发布

维护者在 `main` 上确定正式版本，同步核对 `PROJECT_RELEASE.env`、两个 README
和 `CHANGELOG.md` 顶部条目。分别创建发布标签和 GitHub Release。
自动同步工作流只回写 `dev`。
