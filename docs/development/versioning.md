# Development versioning

`VERSION` is the release source of truth. A development cycle records an
immutable base commit and derives a monotonic development number from the
first-parent integration history of `dev` since that base.

The displayed form is:

```text
<next-release>-dev<N>
```

`N` changes once per integration commit. It is not calculated from a moving
`main..dev` comparison, and contributor pull requests do not edit release
metadata as a side effect. A maintainer or release automation updates the
version at the integration boundary.

Stable releases update `VERSION`, `PROJECT_RELEASE.env`, both README files, and
the top `CHANGELOG.md` entry together. The release tag and GitHub Release are
created separately.
