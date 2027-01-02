# Branch policy

## Stable branch

`main` is a maintainer-only release branch. Contributors send ordinary work to
`dev`. Maintainers merge release, hotfix, and backport pull requests into
`main` after the required checks and review are complete. `main` cannot be
deleted or force-updated.

## Development branch

`dev` is the integration branch for ordinary contributions. Contributors send
pull requests from their topic branches. The ruleset requires a pull request,
maintainer approval, CODEOWNERS approval, and the quality checks for contributor
changes. Maintainers may delete or force-update `dev` when resetting or
rebuilding the integration branch.

## Promotion

A release pull request records the validation scope and changes `main` only
after the relevant quality evidence is available. Hotfixes merged directly to
`main` must be synchronized back to `dev`.

## Branch cleanup

GitHub can delete a topic branch immediately when its PR merges. The 24-hour
buffer applies only to the hourly **Clean up integrated branches** workflow
for leftover branches in this repository.

The workflow considers `feat/`, `feature/`, `fix/`, `perf/`, `profiles/`,
`chore/`, `docs/`, `test/`, `ci/`, `refactor/` and `hotfix/`. It deletes a
branch only when its tip equals or is an ancestor of `dev` (zero commits
ahead), GitHub confirms at least 24 hours since the last branch activity,
and no open PR uses it as its source or target. Creating a branch from an
old commit starts a new buffer. A squash can leave unique commits behind,
in which case the scheduled cleanup keeps the branch.

Protected branches, the default branch, `main`, `dev` and other namespaces
such as `release/` are excluded. To exempt additional long-lived branches
from scheduled cleanup, list their exact names separated by whitespace in
the repository Actions variable `BRANCH_CLEANUP_KEEP`. Manual runs on
`main` preview by default. The run summary records branch names and SHAs.
