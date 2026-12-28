# Changelog

[![commits since latest](https://img.shields.io/github/commits-since/imazen/zenpsy/latest?style=flat-square)](https://github.com/imazen/zenpsy/releases)

All notable changes to the publishable crates in `imazen/zenpsy` are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), with entries ordered by user impact.

## [Unreleased]

### QUEUED BREAKING CHANGES

- None currently queued.

---

## zenpsy-api

### [0.1.3] - 2026-12-28

100% additive, backwards-compatible contract refinement for codec rate-distortion loops and zero-allocation multi-alternative `PatchSession` search.

#### Added
- **Multi-alternative patch staging (`StagedPatchSession`, `StageDecision`, `DynStagedPatchSession`):**
  - Added `StagedPatchSession: PatchSession` (`has_staged`, `stage_patch`, `commit_staged`, `discard_staged`) with `StageDecision::{KeepAsBest, Discard}` so encoders comparing two or more alternative patches for a block retain the callback-selected winner in session scratch and commit in place without re-evaluating it or allocating per probe.
  - Added `PatchSession::as_staged(&self)` and `PatchSession::as_staged_mut(&mut self)` (default `None`) so generic `P: PreparePatchSession` callers and `Box<DynPatchSession>` users discover checked staging dynamically without duplicating encoder entry points.
  - Enforced state-machine invariants in `PreparedPatchSession` and `Erased`: requires both `as_staged` and `as_staged_mut` to expose checked staging, validates bounds/formats/outputs, verifies `KeepAsBest` actually populated the staged slot (`ErrorKind::Internal` otherwise), discards the staged slot if `commit_staged()` fails, returns `ErrorKind::InvalidConfig` when `commit_staged()` is called with nothing staged, and clears stale staged state on committed-state mutations (`apply_patch`, `with_apply_patch`, `try_patch(Commit)`, `reset_candidate`, even on post-mutation error) and `release_scratch`.
- **RDO-safe scalar selection (`Evaluation::rdo_score` and `EvaluationRef::rdo_score`):**
  - Single zero-allocation pass selecting strictly from `ScoreSpec` descriptors (immune to runtime `+inf` value flips between candidates): prefers the first non-`SpatialPooling::Max` `ScoreScale::LinearEnergy` score with finite `perfect`, then the first non-`Max` score with finite `perfect`, then `primary_score()`.
- **Advisory SDR input layout preference (`InputFormatPreference`, `Metric::preferred_input_format`, `NoReferenceMetric::preferred_input_format`):**
  - Added `#[non_exhaustive] pub enum InputFormatPreference { Unspecified, SrgbU8Packed, LinearRgbF32Planar, LinearRgbF32Packed }` (default `Unspecified`) as a speed hint for opaque SDR BT.709 images (`<= 8` bits), avoiding brittle `MetricId::family()` string matching while leaving `> 8`-bit SDR, HDR, wide-gamut, gray, and alpha inputs untouched.
- **Runtime patch capability & alignment queries:**
  - Added `PreparePatchSession::supports_patch_session(&self) -> bool` (default `true`) and advisory `PreparePatchSession::patch_alignment_pixels(&self) -> Option<u32>` (default `None`), forwarded on `PreparedReference`, `Erased`, `Box`, and `DynWarmReference` (with `PreparedReference::prepare_patch_session` failing fast with `ErrorKind::UnsupportedRequest` when `supports_patch_session()` is `false`, and `DynWarmReference::supports_patch_sessions()` reflecting the runtime predicate).
  - Added `PrepareRegion::region_alignment_pixels(&self) -> Option<u32>` (default `None`), forwarded on `PreparedReference`, `Erased`, `Box`, and `DynWarmReference`, declaring a required region alignment enforced in both `PreparedReference::plan_region` and `PreparedReference::prepare_region` with `ErrorKind::InvalidInput` for misaligned origins or misaligned interior dimensions (permitting aligned partial tiles reaching the frame edge).

#### Fixed
- **`Box<P>` shared-evaluation forwarding:** `impl<P: WarmReference + ?Sized> WarmReference for Box<P>` now forwards `evaluate_shared` and `with_evaluation_shared` instead of falling back to `ErrorKind::UnsupportedRequest`.
- **Post-commit cancellation safety on `PreparedPatchSession`:** `apply_patch`, `with_apply_patch`, and `reset_candidate` no longer run a trailing `opts.checkpoint()` after the native session has already mutated committed state, preventing a post-commit `Err(Stopped)` from contradicting committed state.
- **Contract & documentation clarity:** Clarified `EvalOpts::with_max_threads` to require serial fallback for `n = 1`, documented `score_shared` / `with_evaluation_shared` probing and scratch semantics, added a compiled `choose_patch` doctest on `StagedPatchSession` (with a matching example in `zenpsy-api/README.md`), removed stale `SimpleRgbMetric`/`SimpleRgbAdapter`/`ResourcePlan::{combine_warm, at_cores}` references from `zenpsy-api/README.md`, fixed the repository link in `src/lib.rs`, and updated `docs/zenpsy-map-and-codec-contract.md`.

*(Prior `zenpsy-api` releases `0.1.0`–`0.1.2` were published from `imazen/zenpixels` before `zenpsy` moved to its own repository.)*

---

## zenpsy-testkit

### [0.1.3] - 2026-12-28

Conformance suite expansion matching `zenpsy-api 0.1.3`.

#### Changed
- **Default `max_threads(1)` enforcement in `MetricProfile::new()`:** `MetricProfile::new()` now defaults to `with_max_threads(Some(true))`, matching the `zenpsy-api` serial-fallback requirement for `EvalOpts::with_max_threads(NonZeroUsize::MIN)`. Metrics that intentionally refuse `max_threads(1)` must opt out explicitly via `.with_max_threads(Some(false))` or `.with_max_threads(None)`.
- **Full-score oracle parity in `check_patch_session`:** Patch session oracle checks now compare every emitted score (including secondary `rdo_score()` values, not only `scores[0]`) against the full-frame splice oracle.

#### Added
- **`check_staged_patch_session`:** Verifies the full `StagedPatchSession` state machine (`as_staged`/`as_staged_mut` discovery, empty `commit_staged` -> `InvalidConfig`, multi-alternative `Discard`/`KeepAsBest`/`Discard` search, full-score oracle parity, read-only preservation across `probe_patch`/`try_patch(Rollback)`/errors, committed-baseline replacement semantics, and raw-session invalidation on `apply_patch`, `try_patch(Commit)`, `reset_candidate`, and `release_scratch`).
- **`check_max_threads_one`:** Dedicated check enforcing serial fallback for `EvalOpts::with_max_threads(NonZeroUsize::MIN)` on every supported input domain (also run by default in `check_metric`).
- **`MetricProfile::with_supports_patch_session(bool)`:** Defaults to `true` so a metric whose `supports_patch_session()` accidentally returns `false` cannot pass `check_patch_session` vacuously; pass `false` to verify intentional fast-fail refusal.
- **`preferred_input_format()`, alignment, `score_shared`, and localized `rdo_score()` gradient checks:**
  - `check_input_admission` and `check_identity_and_scores` verify `preferred_input_format()` consistency with `MetricProfile` and stability across calls.
  - `check_patch_session` verifies `supports_patch_session()`, rejects `Some(0)` from `patch_alignment_pixels()`, verifies `score_shared` parity while a `PreparedPatchSession` is live, and runs a two-zone localized perturbation check verifying `rdo_score()` improves under a competing worst-case distortion elsewhere in the frame (supporting both finite-`loss()` metrics and PSNR-only metrics with `loss() == None`).
  - `check_prepare_region` verifies concurrent multi-threaded `score_shared`, rejects `Some(0)` from `region_alignment_pixels()`, tests misaligned interior rectangles (`ErrorKind::InvalidInput`), and aligns valid test rectangles to the declared alignment.
  - `check_prepared_reference` verifies `score_shared` and `with_evaluation_shared` parity and error propagation whenever supported.

*(Prior `zenpsy-testkit` releases `0.1.0`–`0.1.1` were published from `imazen/zenpixels`.)*
