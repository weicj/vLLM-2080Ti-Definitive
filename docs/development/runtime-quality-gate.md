# Runtime quality gate

Runtime changes are merged in two stages. `dev` accepts an experimental change
when its boundary is explicit. `main` and recommended Profiles require evidence
for correctness, resource safety, performance, and real-task quality.

## Required evidence

The pull request must identify the baseline and candidate, exact environment,
hardware topology, model, checkpoint, weight and KV precision, MTP or speculative
settings, context, concurrency, command, repeated results, and known limits.

Correctness must cover the affected route and its fallback. Capacity checks must
include startup and memory behavior. Performance claims use the same environment
for baseline and candidate and report repeated runs. Quantization and
speculative changes include representative real-task quality checks when
applicable.

## Promotion states

- `experimental` is allowed in `dev` and uses `EXPERIMENTAL=1` under an
  `experimental/` Profile directory.
- `validated` requires the documented capacity, throughput, correctness, and
  quality evidence.
- `supported` and recommended routes require maintainer review and synchronized
  English and Simplified Chinese documentation.

Benchmark logs and model files stay outside the repository. Link the retained
artifact from the pull request.
