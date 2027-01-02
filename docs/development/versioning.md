# Development versioning

`VERSION` is the release source of truth. A development version uses the next
release line and a development distance:

```text
<next-release>-dev<N>
```

`N` is the exact number of commits reachable from `dev` that are not reachable
from `main`:

```bash
git rev-list --count main..dev
```

This makes the development version traceable to the branch graph. Maintainers
update `VERSION` after integrating work into `dev`, and the value must match
that count. Ordinary contributor pull requests should not edit release
metadata as a side effect. If `main` advances for a release or hotfix, the
maintainer synchronizes `dev` and recalculates the distance before the next
development integration.

The repository provides `tools/validate_dev_version.sh` and a push workflow for
this check. The workflow is a consistency signal after integration. Release
promotion still requires maintainer review and the runtime evidence gate.

Stable releases update `VERSION`, `PROJECT_RELEASE.env`, both README files, and
the top `CHANGELOG.md` entry together. The release tag and GitHub Release are
created separately.
