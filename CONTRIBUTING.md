# Contributing

This repository is a hardware-focused fork of upstream vLLM for SM75/Turing
serving. Contributions must preserve upstream attribution and the identity of
vLLM 2080 Ti Definitive Edition.

## Branch flow

- `main` is maintainer-only. Contributors must not push to it or target it with
  ordinary feature pull requests.
- Ordinary pull requests target `dev`.
- Maintainers promote validated work from `dev` to `main` through a release,
  hotfix, or backport pull request.
- Feature branches should start from the latest target branch and use names such
  as `feat/<topic>`, `fix/<topic>`, `perf/<topic>`, `docs/<topic>`, or
  `chore/<topic>`.
- Delete temporary branches after merge. Keep one logical change in each pull
  request.

## Quality validation

Runtime, kernel, launcher, scheduler, CUDA Graph, KV cache, quantization,
speculative decoding, Prefix Cache, topology, and Profile changes require
quality evidence before merge.

A runtime pull request must provide all of the following:

- Correctness or regression test results.
- Target-hardware smoke results.
- Baseline and candidate results from the same environment.
- Capacity and memory behavior.
- Repeated performance results with the run count and median or equivalent
  summary.
- Real-task quality results when the change can affect output quality or
  speculative acceptance.
- Known limitations and fallback behavior.

The evidence must identify the commit or image, hardware and topology, model and
checkpoint, weight precision, KV precision, MTP or speculative settings,
context, concurrency, command, and result. Synthetic throughput alone does not
promote a route.

A change may enter `dev` as an experimental implementation when its boundaries
are explicit. Experimental Profiles belong under the relevant `experimental/`
directory and set `EXPERIMENTAL=1`. A route cannot enter `main`, become a
recommended Profile, or be described as `validated` until the documented
capacity, throughput, correctness, and quality evidence exists.

## Required checks

Run the relevant subset before requesting review:

```bash
bash -n build.sh launcher.sh tools/validate_profiles.sh
bash tools/validate_profiles.sh
python3 -m py_compile <changed-python-files>
git diff --check
```

Launcher and Profile changes also require the relevant schema and
`launcher.sh --print-config` checks. Runtime kernel or graph-policy changes
require a real benchmark or smoke result.

## Profiles and documentation

- Profiles contain route parameters only.
- Global service settings stay in the launcher or instance configuration.
- Profile READMEs are the source of truth for shipped routes.
- English and Simplified Chinese documentation must stay consistent.
- Benchmark claims must retain model, precision, MTP, context, hardware, and
  benchmark method.

## Repository hygiene

Do not commit model weights, logs, caches, run outputs, temporary workspace
state, or generated native artifacts. Store large benchmark artifacts outside
the repository and link them from the pull request.

## Versioning and releases

The workflow derives the next patch from `main:VERSION` and updates the
[development version](docs/development/versioning.md) on dev automatically.
The `-devN` suffix counts every commit in `main..dev`, including the sync
commit. Leave version changes to the workflow and release maintainers.

A release updates `VERSION`, `PROJECT_RELEASE.env`, both READMEs, and the top
`CHANGELOG.md` entry together. A Git tag and a GitHub Release are separate
release actions.

## Commit messages

Use a concise action-oriented subject. The repository commonly uses `fix:`,
`feat:`, `perf:`, `docs:`, `chore:`, `profiles:`, and `release:` prefixes. Add
a body for non-trivial behavioral, runtime, compatibility, or multi-file
changes. State the reason, boundary, and validation that was actually run.
