# Use zenpsy in held-out evaluation

The dataset host establishes which split a run can read. The application
binds the approved input and output policy to the work it passes to zenpsy.
`zenpsy-api` supplies score contracts, native frame views, cancellation,
reference preparation, and metric identities. A metric receives frames and
evaluation options. Object credentials, scope approval, and audit storage
belong at the caller or runner boundary.

## Score frames from an authorized reader

Use the storage layer's governed open before loading images or labels. With
an IMIJ-set input, use the [governed scope reader](https://github.com/imazen/imi/blob/main/imij-set/FORMAT.md#governed-held-out-scopes)
and carry the returned receipt alongside the run. Preserve pixel format,
stride, color metadata, orientation, and HDR signal through the caller's
declared preparation step. Bind that step and any viewing settings to the
run revision.

- Use `EvalOpts::new()` for score-only evaluation. Admit a map or diagnostic
  output only under a policy that explicitly permits it. The host owns the
  output decision even when the metric can produce an output in memory.
- Use `prepare_reference` or the runner's warm backend to reuse reference
  work within the approved scope. Charge source staging, decoded batches and
  prepared metric state to the run's budget. Drop retained data on completion,
  cancellation, and errors. Keep governed data out of ordinary shared caches.
- Use `MetricId` and the chosen score key to describe the computation.
  Bind the resolved implementation, model or parameter revision, inputs,
  preparation, and output protocol in the run record as well. Keep the approval
  receipt with that record and with released results.
- Consume scores through the runner's borrowed result callback or directly
  in the application. For a governed confirmatory run, use an in-memory
  aggregation path and release only the approved summaries. Keep per-pair
  values, feature arrays, images, maps, and payload-bearing error messages
  out of files and durable logs.

Today `Runner::run` accepts a caller-supplied candidate provider and result
callback. The ordinary CLI reads files and archive entries and can produce
row-level output. Its archive selectors, resource budgets, and cache switches
are general scoring tools. Use a host integration with governed input and
output admission for a protected split.

## Runner integration to add

At the job boundary, bind the admitted reader, the pinned dataset and split
revision, the run receipt, and an output sink to one run. Construct workers
from that admitted reader. Apply its policy to indexing, coalescing,
lookahead, retries, and worker cloning. A cache hit must pass the same
admission as a remote read. Refuse a governed run whose reader or output sink
can spill payloads.

Reuse the frame and metric contracts in `zenpsy-api`; keep governance in the
application and runner. Rust and Python callers can share the same contract
for identity, resource limits, and permitted results while keeping their
own metric implementation. Audit once per scope open and result release in
the host, outside the per-frame scoring loop.

Validate sorted pair coverage and exact scores against an ordinary local
oracle. Cover native HDR input, warm-cache denial, retries with a single
durable grant, and release refusal for a partial or cancelled run. Use
synthetic governed fixtures when checking for protected bytes left on disk.
