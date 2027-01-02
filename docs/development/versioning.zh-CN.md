# 开发版本规则

`VERSION` 是发布版本的事实来源。开发版本使用下一发布线和开发距离，格式为：

```text
<下一发布版本>-dev<N>
```

`N` 是 `dev` 可达、但 `main` 不可达的提交数量，等价于：

```bash
git rev-list --count main..dev
```

这样开发版本可以直接对应分支图。维护者在工作合入 `dev` 后更新 `VERSION`，并保证它与
上述数量一致。普通贡献 PR 不应顺带修改发布元数据。如果 `main` 因发布或热修复向前推进，
维护者应先同步 `dev`，再重新计算下一次开发集成所使用的距离。

仓库提供 `tools/validate_dev_version.sh` 和 push workflow 做一致性检查。这个 workflow 用于
合入后的状态提示，发布晋级仍然需要维护者审核和运行时证据门禁。

稳定发布要同步更新 `VERSION`、`PROJECT_RELEASE.env`、两个 README 和 `CHANGELOG.md` 顶部
条目。Release tag 和 GitHub Release 分别创建。
