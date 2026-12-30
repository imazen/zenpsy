# zenpsy-api [![CI](https://img.shields.io/github/actions/workflow/status/imazen/zenpsy/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/zenpsy/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/zenpsy-api?style=flat-square)](https://crates.io/crates/zenpsy-api) [![docs.rs](https://img.shields.io/docsrs/zenpsy-api/latest?style=flat-square)](https://docs.rs/zenpsy-api/latest/zenpsy_api/) [![deps.rs](https://deps.rs/crate/zenpsy-api/latest/status.svg?style=flat-square)](https://deps.rs/crate/zenpsy-api) [![MSRV](https://img.shields.io/badge/MSRV-1.89-52525b?style=flat-square)](https://github.com/imazen/zenpsy/blob/main/zenpsy-api/Cargo.toml) [![license](https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue?style=flat-square)](#license--support)

Pure safe-Rust traits for still-image quality metrics — full-reference scorers comparing a candidate to its original (Butteraugli, Zensim, SSIMULACRA2, PSNR) and no-reference scorers judging a single image alone.

`zenpsy-api` contains **no metric math of its own**. Libraries, encoders, and benchmarks depend on this small trait crate so callers can swap metrics without changing scoring code; applications pair it with an adapter (`butteraugli`, `zensim`, `fast-ssim2`, or a custom ~30-line impl below).

`no_std + alloc` by default · Pure safe-Rust · Rust 1.89+ (edition 2024) · re-exports [`zenpixels`](https://github.com/imazen/zenpixels) 0.6 at `zenpsy_api::zenpixels` and `how_far` at `zenpsy_api::how_far`.

## Quick start: score frames with any metric

```toml
[dependencies]
zenpsy-api = "0.1"
almost-enough = "0.4" # optional: cross-thread cancellation token (`Stopper`)
```

Wrap decoded buffers in `FrameView`, then call `zenpsy_api::score` (one-shot) or `zenpsy_api::prepare_reference` (precompute reference once). Chain `EvalOpts` for thread caps, cancellation, and opt-in heatmaps (full compiling sample: [`examples/zenpsy-examples/examples/generic_scoring.rs`](https://github.com/imazen/zenpsy/blob/main/examples/zenpsy-examples/examples/generic_scoring.rs)):

```rust,ignore
use std::error::Error;
use std::num::NonZeroUsize;
use almost_enough::Stopper;
use zenpsy_api::how_far::StopOnly;
use zenpsy_api::zenpixels::{PixelView, formats};
use zenpsy_api::{
    ErrorKind, EvalOpts, Evaluation, FrameView, Metric, PrepareReference, is_stopped,
    prepare_reference,
};

fn score_many<M: Metric + PrepareReference>(
    metric: &mut M, orig_rgb: &[u8], candidates: &[&[u8]],
    w: u32, h: u32, want_map: bool, stop: &Stopper,
) -> Result<(), Box<dyn Error>> {
    let reference = FrameView::from(PixelView::from_bytes(orig_rgb, w, h, &formats::RGB8_SRGB)?);
    let pulse = StopOnly::new(stop.clone());
    let base = EvalOpts::new().with_pulse(&pulse).with_max_threads(NonZeroUsize::new(2).unwrap());
    let mut prepared = prepare_reference(metric, &reference, base)?;
    let opts = if want_map { base.with_native_map() } else { base };
    for (i, bytes) in candidates.iter().enumerate() {
        let cand = FrameView::from(PixelView::from_bytes(bytes, w, h, &formats::RGB8_SRGB)?);
        match prepared.score(&cand, opts) {
            Ok(eval) => {
                let primary = eval.primary_score().expect("checked scoring guarantees >= 1 score");
                println!("candidate {i}: {} = {:.4} (loss={:?})", primary.spec.key(), primary.value, primary.loss());
                if let Some(map) = eval.primary_map() {
                    println!("  map '{}' ({}x{}), center loss={:?}", map.spec.key(), map.width(), map.height(), map.loss_at(map.width() / 2, map.height() / 2));
                }
            }
            Err(err) if is_stopped(&err) => return Err("cancelled".into()),
            Err(err) if err.error().kind() == ErrorKind::DimensionMismatch => continue,
            Err(err) => return Err(err.into()),
        }
    }
    Ok(())
}
```

For protected datasets, see [held-out evaluation](../docs/GOVERNED_EVALUATION.md)
for frame preparation, score-only output, and the runner boundary.

## Swapping in a concrete metric

Enable `butteraugli`'s `zenpsy` feature (`default-features = false` drops `imgref`/`rgb`) and pass `butteraugli::ButteraugliMetric` into `prepare_reference` / `score` (full sample: [`examples/zenpsy-examples/examples/butteraugli_adapter.rs`](https://github.com/imazen/zenpsy/blob/main/examples/zenpsy-examples/examples/butteraugli_adapter.rs)):

```toml
[dependencies]
zenpsy-api = "0.1"
butteraugli = { version = "0.10", default-features = false, features = ["rayon", "zenpsy"] }
```

```rust,ignore
use butteraugli::{ButteraugliMetric, ButteraugliParams, Numerics};
use zenpsy_api::zenpixels::{PixelView, formats};
use zenpsy_api::{EvalOpts, Evaluation, FrameView, prepare_reference};

// Diffmap generation is controlled per call by `EvalOpts` (score-only by default).
let params = ButteraugliParams::new()
    .with_intensity_target(250.0)        // display peak in nits (default: 80.0)
    .with_numerics(Numerics::LibjxlExact);
let metric = ButteraugliMetric::with_params(params);

let ref_frame = FrameView::from(PixelView::from_bytes(&orig, w, h, &formats::RGB8_SRGB)?);
let dist_frame = FrameView::from(PixelView::from_bytes(&dist, w, h, &formats::RGB8_SRGB)?);

let mut prepared = prepare_reference(&metric, &ref_frame, EvalOpts::new())?;
let eval = prepared.score(&dist_frame, EvalOpts::new().with_map(ButteraugliMetric::MAP_KEY))?;
let max = eval.primary_score().unwrap();         // "butteraugli_max"
let p3  = eval.score("butteraugli_pnorm3").unwrap();
let map = eval.map(ButteraugliMetric::MAP_KEY).unwrap();
println!("max={:.4} pnorm3={:.4} map={}x{}", max.value, p3.value, map.width(), map.height());
```

- **`zensim`** (feature `zenpsy`): [`zensim`](https://github.com/imazen/zensim) implements `Metric` and `PrepareReference` directly on `zensim::Zensim` (primary score `"zensim"`, map key `zensim::zenpsy::MAP_KEY`).
- **`fast-ssim2`** (feature `zenpsy`): [`fast-ssim2`](https://github.com/imazen/fast-ssim2) exposes `fast_ssim2::zenpsy::Ssimulacra2` implementing `Metric`, `PrepareReference`, `PrepareRegion`, and `PreparePatchSession` (primary score `"ssimulacra2"`, map key `fast_ssim2::zenpsy::MAP_KEY`).

## Non-sRGB, ICC, wide-gamut, and alpha inputs

Metrics accept only the exact color space and layout they declare (for example BT.709 `RGB8_SRGB` or linear BT.709 `RGBF32_LINEAR`) and **refuse** ICC profiles, wide-gamut primaries, alpha, or pending EXIF rotations with `ErrorKind::UnsupportedInput`.

- **Built-in optional normalizers (`features = ["alpha", "convert"]`):**
  - `zenpsy_api::alpha` (`MattePattern`, `NormalizedFrame`, `normalize`): composites alpha-bearing SDR frames onto a deterministic linear-light wave/noise pattern (zero-copy on opaque frames).
  - `zenpsy_api::convert` (`ConvertedFrame`, `LinearPlanes`, `to_srgb8`, `to_linear_bt709`, `to_linear_bt709_planes`): converts tagged Display P3, BT.2020, YCbCr planar, or HDR PQ/HLG (with explicit `Option<DiffuseWhite>`) into BT.709 sRGB or linear BT.709 `f32` via `zenpixels-convert`.
- **ICC / CMYK inputs:** refuse untagged or unknown-transfer frames and convert explicitly via [`zenpixels-convert`](https://github.com/imazen/zenpixels/blob/main/zenpixels-convert/README.md) with `cms-lcms` first (full compiling sample: [`examples/zenpsy-examples/examples/cms_convert.rs`](https://github.com/imazen/zenpsy/blob/main/examples/zenpsy-examples/examples/cms_convert.rs)).

## Three things worth knowing up front

1. **Always call the checked functions, not raw trait methods.** Call `score`, `prepare_reference`, `score_image`, and methods on `PreparedReference` / `PreparedPatchSession`. They check dimensions, pending rotations, pixel caps, cancellation, and returned outputs.
2. **Every metric keeps its own scale; `Score::loss()` gives a consistent direction.** `score.value` keeps the metric's original units; `score.loss()` converts it into a non-negative, lower-is-better distance from `perfect` (`0.0` = identical, not `[0, 1]`, not comparable across different metrics, `None` when no finite perfect exists such as PSNR).
3. **No silent conversions or auto-rotation, and typed errors.** `FrameView` preserves exact pixel layout, row strides, and color space. Failures return `whereat::At<MetricError>` — branch on `err.error().kind()` or `zenpsy_api::is_stopped(&err)`.

## Encoder block loops: choosing the best patch

When an encoder edits one rectangular block inside a full frame, `PreparedReference::prepare_patch_session` updates the metric incrementally instead of rescoring the whole image. Use `try_patch` when comparing **one** alternative against the current pixels; use `StagedPatchSession` (via `session.as_staged_mut()`) when comparing **two or more** alternatives so the winner is saved in session scratch and committed without a second evaluation:

```rust,ignore
use zenpsy_api::zenpixels::PixelRect;
use zenpsy_api::{
    ErrorKind, EvalOpts, EvaluationRef, FrameView, MetricError, MetricResult,
    PatchSession, PreparedPatchSession, StageDecision, fail,
};

/// Compare `candidates` against the current pixels for `block` and commit the cheapest.
/// Returns `None` if the current pixels were already cheapest.
fn choose_patch<S: PatchSession>(
    session: &mut PreparedPatchSession<S>,
    block: PixelRect,
    candidates: &[(FrameView<'_>, f64)], // (block pixels, bit cost)
    current_bits: f64,
    lambda: f64,
    opts: EvalOpts<'_>,
) -> MetricResult<Option<usize>> {
    // `rdo_score()` avoids maximum-pooled scores whose gradient is flat on non-worst blocks.
    let cost = |eval: &EvaluationRef<'_>, bits: f64| match eval.rdo_score().and_then(|s| s.loss()) {
        Some(loss) => Ok(loss + lambda * bits),
        None => fail(MetricError::new(ErrorKind::UnsupportedRequest)),
    };
    let mut best_cost = f64::INFINITY;
    let mut winner = None;
    session.with_current(&mut |eval| { // the current pixels compete too
        best_cost = cost(eval, current_bits)?;
        Ok(())
    })?;

    if let Some(staged) = session.as_staged_mut() {
        staged.discard_staged(); // clear any leftover winner from an earlier block
        for (i, (patch, bits)) in candidates.iter().enumerate() {
            staged.stage_patch(block, patch, opts, &mut |eval| {
                let c = cost(eval, *bits)?;
                if c < best_cost {
                    best_cost = c;
                    winner = Some(i);
                    Ok(StageDecision::KeepAsBest) // callback decides; session does not compare
                } else {
                    Ok(StageDecision::Discard)
                }
            })?;
        }
        if winner.is_some() {
            staged.commit_staged()?; // applies the saved winner without re-evaluating it
        }
    } else {
        for (i, (patch, bits)) in candidates.iter().enumerate() {
            session.with_probe_patch(block, patch, opts, &mut |eval| {
                let c = cost(eval, *bits)?;
                if c < best_cost { best_cost = c; winner = Some(i); }
                Ok(())
            })?;
        }
        if let Some(i) = winner {
            session.with_apply_patch(block, &candidates[i].0, opts, &mut |_| Ok(()))?;
        }
    }
    Ok(winner)
}
```

## Implementing a metric

Implement `Metric::id`, `Metric::evaluate`, and `Evaluation::scores` (plus optional metadata like `score_specs`, `map_specs`, `min_size`, `preferred_input_format`):

```rust,ignore
use zenpsy_api::zenpixels::formats;
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, Evaluation, FrameView, Metric, MetricError, MetricId,
    MetricResult, Score, ScoreSpec, fail, implementation,
};

pub struct MeanAbsDiff;
pub struct MadOutput(f64);
static MAD_SPEC: ScoreSpec = ScoreSpec::new("mad", Direction::Lower).with_perfect(0.0);

impl Evaluation for MadOutput {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&MAD_SPEC, self.0))
    }
}

impl Metric for MeanAbsDiff {
    type Output = MadOutput;
    fn id(&self) -> MetricId { MetricId::new("mad", implementation!(1)) }
    fn score_specs(&self) -> &[ScoreSpec] { core::slice::from_ref(&MAD_SPEC) }
    fn min_size(&self) -> Option<(u32, u32)> { Some((1, 1)) }
    fn evaluate(&mut self, r: &FrameView<'_>, c: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<MadOutput> {
        opts.checkpoint()?;
        if opts.diagnostics() { return fail(MetricError::new(ErrorKind::NoMap)); }
        let (FrameView::Packed(r), FrameView::Packed(c)) = (r, c) else {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        };
        if !r.orientation().is_identity() || !c.orientation().is_identity()
            || r.format() != &formats::RGB8_SRGB || c.format() != &formats::RGB8_SRGB
        {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        }
        if (r.width(), r.height()) != (c.width(), c.height()) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let (mut sum, mut count) = (0u64, 0u64);
        for y in 0..r.height() {
            for (&a, &b) in r.row(y).iter().zip(c.row(y)) {
                sum += u64::from(a.abs_diff(b));
                count += 1;
            }
        }
        Ok(MadOutput(sum as f64 / count as f64))
    }
}
```

Enable the optional `implementer-helpers` feature for ready-made RGB validation (`helpers::validate_rgb`, `helpers::extract_rgb`), map checks, and `helpers::Assessment`. Test your metric with [`zenpsy-testkit`](https://github.com/imazen/zenpsy/blob/main/zenpsy-testkit/README.md).

## More capabilities

| Need | Where to look |
|---|---|
| Score via `&self` (while a session is open, or across threads when `P: Sync`) | `prepared.score_shared(&candidate, opts)` / `with_evaluation_shared` (optional: default returns `UnsupportedRequest`; probe before opening a session) |
| Store different metric types behind `dyn` | `Erased::new(metric)` with `DynMetric` / `DynPrepareReference` (`.enable_sync()`, `.enable_region()`, `.enable_patch()`; `DynPrepareReference::supports_patch_sessions` reports wrapper opt-in while `DynWarmReference::supports_patch_sessions` checks the active profile) |
| Single-image (no-reference) metrics | `zenpsy_api::score_image(&mut metric, &image, opts)` or `PairedNoReference` |
| Per-pixel error heatmaps & map-only loops | `EvalOpts::with_native_map()`, `with_map("key")`, `with_maps(&[...])`, `with_map_only` / `with_skip_scores(true)` (`DIAGNOSTIC_DETAIL_LOSS_KEY`, `DIAGNOSTIC_ARTIFACT_KEY`, `DIAGNOSTIC_MASKING_KEY`) |
| Spatial map normalization & RDO score selection | Tag `ScoreSpec` with `ScoreScale` (`Psychophysical` vs `LinearEnergy`), `MapNormalization` (`Density` vs `AdditiveShare`), and `SpatialPooling` (`Mean` / `Lp` / `Max`); call `Evaluation::rdo_score()`, `linear_energy_score()`, and `MapView::visit_rect_densities` |
| Advisory input layout hint (8-bit SDR BT.709) | `Metric::preferred_input_format()` (`InputFormatPreference::{Unspecified, SrgbU8Packed, LinearRgbF32Planar, LinearRgbF32Packed}`) — speed hint only; ignore for >8-bit, HDR, wide-gamut, gray, or alpha and convert explicitly with `zenpsy_api::convert` / `zenpsy_api::alpha` if rejected |
| Visual cues & salience DI | `zenpsy_api::cues` (`CueModel`, `PrepareCueModel`, `PrecomputedCues`, `analyze_cues`) + `MapView::cue_weighted_mean_rect_density` ([`docs/zenpsy-cues-and-pytorch-bridge.md`](https://github.com/imazen/zenpsy/blob/main/docs/zenpsy-cues-and-pytorch-bridge.md)) |
| Cancellation, timeouts, pixel & thread caps | `EvalOpts::with_pulse(pulse)` (`how_far::Pulse`), `with_max_pixels(n)`, `with_max_threads(n)` (every metric must accept `n = 1` by running serially) |
| Pre-allocation RAM/VRAM/time planning | `plan_score`, `plan_prepare`, `PreparedReference::plan_score` / `plan_region` / `plan_patch_session`, `ResourcePlan::combined_prepare_and_eval_host` ([`docs/zenpsy-resource-planning.md`](https://github.com/imazen/zenpsy/blob/main/docs/zenpsy-resource-planning.md)) |
| Tile & incremental block sessions | `PreparedReference::prepare_region` (`region_alignment_pixels` enforced with `InvalidInput`) and `prepare_patch_session` (`supports_patch_session`, `patch_halo_pixels` influence radius, advisory `patch_alignment_pixels`, `try_patch` for one alternative, `StagedPatchSession` for two or more) |

See [`docs/zenpsy-map-and-codec-contract.md`](https://github.com/imazen/zenpsy/blob/main/docs/zenpsy-map-and-codec-contract.md) for the full metric-vs-codec contract (including `Density` vs `AdditiveShare`, multi-scale halos, and a JPEG XL VarDCT case study).

## Features

- `std` (default off): enables `zenpixels/std` (and `std` on optional `zenpixels-convert`/`archmage`/`magetypes`).
- `implementer-helpers` (default off): exposes `zenpsy_api::helpers` (`validate_rgb`, `extract_rgb`, `validate_map_request`, `Assessment`, `MapData`).
- `alpha` (default off): exposes `zenpsy_api::alpha` (`MattePattern`, `NormalizedFrame`, `normalize`).
- `convert` (default off): exposes `zenpsy_api::convert` (`ConvertedFrame`, `LinearPlanes`, `to_srgb8`, `to_linear_bt709`, `to_linear_bt709_planes`).

## Status & Production Supply Chain

`zenpsy-api` is at `0.1.3` with an evolving API covering still-image quality metrics and visual cues over `zenpixels 0.6` (video/temporal metrics are out of scope for 0.1). Non-dev `[dependencies]` (Pure safe-Rust, `no_std + alloc`):
- **Default features (4 Imazen direct deps):** `zenpixels`, `enough`, `how-far`, `whereat` (plus transitive `bytemuck` and compile-time `bytemuck_derive`).
- **Optional `alpha` / `convert` features:** Imazen `zenpixels-convert`, `archmage`, `magetypes`, `magemath`, `linear-srgb`, `garb`; audited external `bytemuck`, `libm`, `safe_unaligned_simd`, `cfg-if`.

## AI-Generated Code Notice

Developed with AI coding assistance. Not all code has been manually line-reviewed; review critical paths before production use.

## License & Support

Apache-2.0 OR MIT

**Imazen-Supported:** Tier 1 — Core Production · **API (Semver):** Evolving

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Need our dual-licensed `zen*` codecs or imaging servers in closed-source or SaaS projects? One [All Products Pack](https://www.imazen.io/pricing) commercial-permissive license covers all of them (starting at $1 for qualifying startups/OSS).

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
