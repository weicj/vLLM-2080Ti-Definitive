# Development versioning

On `dev`, the version is the next patch after `main:VERSION` followed by
`-devN`. Both `0.3.10` and `0.3.10-post1` lead to `0.3.11-devN`.
After a stable `0.3.11` release the next line is `0.3.12-devN`.

`N` counts every commit reachable from dev but absent from main, including
merge commits and the version update itself. A squash followed by a version
commit normally adds two. If dev starts at the main tip, the first version
commit gives `dev1`. A release or a branch reset can reduce the count.

## Automatic updates

The **Sync development version** workflow runs on pushes to dev. A main
update also requests a run on dev. Contributors leave version metadata alone.
The workflow waits briefly to group consecutive merges and updates `VERSION`
and the two README dev links in one commit. It verifies the count before
publishing and discards the candidate if dev has moved. An already aligned
checkout produces no commit.

Only the dev job uses the `dev-version` environment and its
`DEV_VERSION_SSH_KEY` for publishing. Keep that environment restricted to
the dev branch. The dev ruleset exception applies to **all writable deploy
keys** in the repository. Review this before adding any more keys.

To recover after an interrupted run, dispatch the workflow on dev. To check
the remote version from a full clone, run

```bash
git fetch origin main dev
git rev-list --count origin/main..origin/dev
git show origin/dev:VERSION
```

From a clean, up-to-date dev checkout, run `bash tools/validate_dev_version.sh`
to verify both the release line and distance locally.

## Stable releases

Maintainers set the stable version on main and align `PROJECT_RELEASE.env`,
both READMEs and the top `CHANGELOG.md` entry. Create the release tag and
GitHub Release separately. The sync workflow only writes to dev.
