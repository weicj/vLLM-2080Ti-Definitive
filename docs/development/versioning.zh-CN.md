# 开发版本规则

`VERSION` 是发布版本的事实来源。每个开发周期记录一个不可变的开发基准 commit，并根据
`dev` 从该基准开始的 first-parent 集成历史生成单调递增的开发序号。

版本格式为：

```text
<下一发布版本>-dev<N>
```

`N` 每次集成提交增加一次。它不能根据不断变化的 `main..dev` 对比临时计算，普通贡献 PR
也不应顺带修改发布元数据。版本号由维护者或发布自动化在集成边界更新。

稳定发布要同步更新 `VERSION`、`PROJECT_RELEASE.env`、两个 README 和 `CHANGELOG.md` 顶部
条目。Release tag 和 GitHub Release 分别创建。
