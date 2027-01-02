# Branch policy

## Stable branch

`main` is a maintainer-only release branch. Contributors send ordinary work to
`dev`. Maintainers merge release, hotfix, and backport pull requests into
`main` after the required checks and review are complete.

## Development branch

`dev` is the integration branch for ordinary contributions. It accepts pull
requests from contributor branches. Direct pushes, force pushes, and branch
deletions are disabled by repository rulesets.

## Promotion

A release pull request records the validation scope and changes `main` only
after the relevant quality evidence is available. Hotfixes merged directly to
`main` must be synchronized back to `dev`.
