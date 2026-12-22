# Zenpsy

Perceptual image quality traits, conformance testkit, resource-planned runner, CLI, and Python bindings over [`zenpixels`](https://github.com/imazen/zenpixels).

## Workspace crates

| Crate / Path | Role |
|---|---|
| [`zenpsy-api`](zenpsy-api/README.md) | `no_std + alloc` shared traits for full-reference & no-reference IQA metrics, spatial maps, cues DI, patch sessions, and pre-allocation resource planning |
| [`zenpsy-testkit`](zenpsy-testkit/README.md) | Conformance test suite and external custom-allocator resource calibration harness for `zenpsy-api` implementers |
| [`crates/zenpsy-runner`](crates/zenpsy-runner/Cargo.toml) | Resource-planned scheduler (`1 ref × N candidates`), bounded `max-diskcache-quota` cache with LRU eviction, predictive HTTP Range streaming/pipelining, and optional `imij-set` archive support |
| [`crates/zenpsy-cli`](crates/zenpsy-cli/Cargo.toml) | `zenpsy` CLI binary over `zenpsy-runner`, Zen image codecs, and published CPU metrics |
| [`python/zenpsy-py`](python/zenpsy-py/README.md) | PyO3 bindings (`zenpsy`) with NumPy/PyTorch adapters |
| [`examples/zenpsy-examples`](examples/zenpsy-examples/Cargo.toml) | End-to-end compiling adapter and CMS conversion examples |

Design notes live in [`docs/zenpsy-resource-planning.md`](docs/zenpsy-resource-planning.md), [`docs/zenpsy-map-and-codec-contract.md`](docs/zenpsy-map-and-codec-contract.md), and [`docs/zenpsy-cues-and-pytorch-bridge.md`](docs/zenpsy-cues-and-pytorch-bridge.md).

## CLI quick start

Compare one reference image with many candidates using SSIMULACRA2 and
Butteraugli. The CLI groups pairs by reference, plans memory before decoding
and prints the primary score of each selected metric.

```sh
zenpsy original.png candidate.jpg candidate.webp
zenpsy originals/ encoded/ --format csv
zenpsy --manifest pairs.csv --metrics fast-ssim2 --format json
zenpsy test.imijset --key 1,2,3 --max-ram 512MiB --max-threads 4 --plan
zenpsy test.imijset --pair 1=2 --pair 1=3 --max-diskcache-quota 256MiB
zenpsy test.imijset --filename original --filename variant
zenpsy reference.imijset candidates.imijset --match-by filename
```

Use the `zenpsy` binary from the `zenpsy-cli` package. Local files can be
PNG, JPEG, WebP, IMI or IMIJ. A candidate directory expands in filename
order. Two directories match exact filenames. Directory scans are nonrecursive.
A two-column CSV manifest accepts an optional `reference,candidate` header
and resolves relative paths against its own directory.

Archive paths can be HTTP or HTTPS URLs. Use `set.imijset#42` or
`set.imijset#name:label` in a path or manifest to select a single entry.
A single set accepts reference-first keys or filenames, or repeated pairs
with numeric keys or names. Use `name:` to disambiguate numeric names.
Two sets match every reference by key by default. Missing or ambiguous
matches are errors. The reader verifies the complete selected entry digest
before decoding its primary image.

## Budgets and output

- `--plan` probes local encoded inputs and archive indexes without decoding
  pixels. It shows predicted bytes, candidate lanes, threads per lane and
  coalesced fetches as `object@offset+length`. Unspecified archive dimensions
  require a header read. Real scoring checks dimensions and rechecks scratch
  against the live warm reference before evaluating.
- `--max-ram` defaults to half of Linux MemAvailable or 512 MiB elsewhere.
  This is admission control over modeled metric memory, frame buffers,
  decoder allowances, reader caches and transport payloads. Decoder estimates,
  allocator overhead, TLS, stacks, metadata and result rows make process RSS
  different from the plan. `--max-threads` bounds compute. Both default
  adapters use a mutable prepared cache and evaluate candidates serially.
- `--http-concurrency` defaults to 4. The CLI divides `--prefetch-bytes`
  (16 MiB by default) between sources, capped by available RAM and disk.
  The range client probes one byte, uses conditional reads with strong ETags
  and requires immutable input. Without a strong validator it isolates opens.
  Servers ignoring ranges use a forward stream that restarts on backward
  misses. A stream without a known size requires a counting pass.
- `--cache-dir` defaults to the user cache directory under `zenpsy`.
  The private `zenpsy-v1` subdirectory allows one exclusive opener. Clones
  share a hard payload byte limit, including pending writes. The limit excludes
  filesystem block rounding and directory overhead. Zero disables disk
  payloads and speculative CLI reads. To disable only lookahead, set
  `--prefetch-bytes 0`.
- `--format table|json|csv` selects output. `--all-scores` emits every declared
  scalar score per metric rather than only the primary score. `--maps` opts into
  native primary maps, written as row-major little-endian f32 in `--map-dir`
  (default `maps`). Names contain the zero-based output row and dimensions.
  Existing files are protected. `--max-map-bytes` defaults to 64 MiB per run
  and is separate from the cache quota.
- `--intensity-target <nits>` sets Butteraugli's display luminance target
  (default 80 for SDR; pass `203` for BT.2408 HDR). `--hdr-diffuse-white <nits>`
  opts into anchoring PQ/HLG frames to an explicit diffuse-white level when
  converting HDR inputs to unclamped linear BT.709 for metrics without native
  HDR support (omitting it fails closed for non-native HDR metrics).
  `--zensim-profile a|b` and `--zensim-hdr pq|hlg|linear` configure the optional
  `zensim` metric.

## Library

`zenpsy-runner` accepts erased adapters through `Backend::Cold` and
`Backend::Warm`. Register one ordered fallback chain per metric. Each
`Runner::run` evaluates one reference group. Its loader can return borrowed
frames or owned pixel buffers. Its callback borrows scores and native maps.
Resource errors can retry unfinished evaluations, so loaders must be repeatable.
Shareable references can run concurrent lanes. Use `Erased::enable_sync`
when the prepared type supports it. A declined shared evaluation retries
serially on the same cache.

The planner queries each metric for native format admission (preserving
native PQ/HLG and wide-gamut layouts when the metric admits them), then tries
unclamped linear BT.709 float (`RGBF32_LINEAR` via `GamutPolicy::PreserveExtended`)
and sRGB byte layouts (for SDR inputs only; HDR inputs never fall back to 8-bit
sRGB and require explicit `Runner::with_hdr_diffuse_white` before linearization).
Packed conversions share storage per frame. Alpha is composited over black in
linear light when dropping it. Planar inputs require native support. The IMI
bridge inspects H.273 CICP, diffuse white, and HDR static metadata (`cLLI` and
`mDCV`) from archive headers and index summaries, passing native-endian U8,
U16, F16, and F32 RGB/Gray layouts across BT.709, Display P3, and BT.2020
(sRGB, linear, PQ, and scene HLG). Local PNG, JPEG, and WebP inputs similarly
preserve CICP, HDR metadata, and recognized matrix+TRC ICC profiles, refusing
unrecognized ICC profiles, non-straight alpha, and pending orientation.

Progress counts completed candidates. Metrics and conversion receive
cooperative cancellation. Loaders and callbacks must also cooperate.
`Source::read_with_pulse` polls while waiting for a fetch. A cancelled wait
leaves the request owned by the source, whose final drop joins all workers.
Network timeouts and arbitrary third-party operations can delay teardown.

## Features and dependencies

The runner uses Rust 1.89+ and the CLI uses Rust 1.93+. Both use the standard
library. Disabling default runner features removes disk caching. The default
runner dependency tree uses registry packages only and contains no concrete
metrics. `http` adds the ureq Rustls client and `imijset` adds the pinned
IMI packages (natively on `zenpixels` 0.6). Cargo resolves optional dependencies
in the shared lockfile, so a fresh workspace may fetch Git sources even for a
core-only build.

The CLI enables `fast-ssim2` and `butteraugli` by default. The optional
`zensim` feature provides Profile A or B via `--metrics zensim`. The pinned
adapter supports the workspace's `zenpsy-api` 0.1.2 map requests and
score selection.
