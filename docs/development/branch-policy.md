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
