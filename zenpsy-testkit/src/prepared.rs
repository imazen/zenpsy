use crate::checks::{Snapshot, expect_error, native, same, snapshot, snapshot_ref};
use crate::fixtures::{OwnedFrame, domains};
use crate::{Conformance, Failure, MetricProfile, fail, profile};
use zenpixels::PixelRect;
use zenpsy_api::*;

/// Test a [`PrepareReference`] implementation without requiring `&mut self`:
/// verifies the prepared cache survives dropping the reference buffer, matches
/// direct warm scoring, invokes `with_evaluation` callbacks exactly once while
/// preserving callback errors, and works after `release_scratch`.
///
/// Use [`check_prepared`] instead if you have `&mut metric` and also want to
/// verify parity against one-shot [`zenpsy_api::score`].
pub fn check_prepared_reference<M: PrepareReference>(metric: &M, p: &MetricProfile) -> Conformance {
    profile(p)?;
    const C: &str = "prepared_reference";
    let (w, h) = p.sample_size;
    if metric
        .reference_memory(w, h)
        .is_some_and(|m| m.persistent_bytes == 0)
    {
        return Err(fail(C, "reported zero persistent reference bytes"));
    }
    for (domain, _) in domains(p).filter(|(_, v)| *v) {
        let r = domain.make(p.sample_size, true, false)?;
        let d = domain.make(p.sample_size, true, true)?;
        let mut raw = native(metric.warm_reference(&r.view(), EvalOpts::new()), C)?;
        let baseline = native(raw.evaluate(&d.view(), EvalOpts::new()), C)?;
        let baseline = snapshot(&baseline, p, p.sample_size, C)?;
        if !baseline.maps.is_empty() {
            return Err(fail(C, "prepared score-only native hook leaked maps"));
        }
        let mut warm = native(prepare_reference(metric, &r.view(), EvalOpts::new()), C)?;
        if p.is_deterministic && !warm.is_deterministic() {
            return Err(fail(
                C,
                "prepared cache does not advertise declared determinism",
            ));
        }
        r.poison_and_drop();
        let out = native(warm.score(&d.view(), EvalOpts::new()), C)?;
        same(&baseline, &snapshot(&out, p, p.sample_size, C)?, p, C)?;
        let opts = if let Some(key) = p.expected_primary_map {
            EvalOpts::new().with_map(key)
        } else {
            EvalOpts::new()
        };
        let expected = native(warm.score(&d.view(), opts), C)?;
        let expected = snapshot(&expected, p, p.sample_size, C)?;
        let mut calls = 0;
        let mut lent = None;
        native(
            warm.with_evaluation(&d.view(), opts, &mut |view| {
                calls += 1;
                lent = Some(snapshot_ref(view, p, p.sample_size, C));
                Ok(())
            }),
            C,
        )?;
        if calls != 1 {
            return Err(fail(C, format!("lending invoked consumer {calls} times")));
        }
        let lent = lent.ok_or_else(|| fail(C, "missing lent assessment"))??;
        same(&expected, &lent, p, C)?;
        let mut sentinel = Some(whereat::at(
            MetricError::new(ErrorKind::UnsupportedRequest)
                .with_metric("testkit-consumer")
                .with_message("consumer sentinel"),
        ));
        let origin = sentinel
            .as_ref()
            .expect("sentinel")
            .frames()
            .filter_map(|f| f.location().map(|l| (l.file(), l.line())))
            .collect::<Vec<_>>();
        let mut calls = 0;
        let err = warm.with_evaluation(&d.view(), opts, &mut |_| {
            calls += 1;
            Err(sentinel.take().expect("first consumer invocation"))
        });
        match err {
            Err(e)
                if calls == 1
                    && e.error().kind() == ErrorKind::UnsupportedRequest
                    && e.error().metric() == Some("testkit-consumer")
                    && e.error().message() == Some("consumer sentinel") =>
            {
                let after = e
                    .frames()
                    .filter_map(|f| f.location().map(|l| (l.file(), l.line())))
                    .collect::<Vec<_>>();
                if !after.starts_with(&origin) {
                    return Err(fail(C, "consumer origin trace was replaced"));
                }
            }
            _ => {
                return Err(fail(
                    C,
                    "consumer failure was swallowed, replaced or repeated",
                ));
            }
        }
        warm.release_scratch();
        let after = native(warm.score(&d.view(), EvalOpts::new()), C)?;
        same(&baseline, &snapshot(&after, p, p.sample_size, C)?, p, C)?;

        // When the prepared reference supports shared (`&self`) scoring, verify
        // parity with `score` and lending callback semantics.
        match warm.score_shared(&d.view(), EvalOpts::new()) {
            Ok(shared_out) => {
                same(
                    &baseline,
                    &snapshot(&shared_out, p, p.sample_size, C)?,
                    p,
                    C,
                )?;
                let mut shared_calls = 0;
                let mut shared_lent = None;
                native(
                    warm.with_evaluation_shared(&d.view(), opts, &mut |view| {
                        shared_calls += 1;
                        shared_lent = Some(snapshot_ref(view, p, p.sample_size, C));
                        Ok(())
                    }),
                    C,
                )?;
                if shared_calls != 1 {
                    return Err(fail(
                        C,
                        format!("with_evaluation_shared invoked consumer {shared_calls} times"),
                    ));
                }
                let shared_lent =
                    shared_lent.ok_or_else(|| fail(C, "missing shared lent assessment"))??;
                same(&expected, &shared_lent, p, C)?;
                let mut shared_err_calls = 0;
                let shared_err = warm.with_evaluation_shared(&d.view(), opts, &mut |_| {
                    shared_err_calls += 1;
                    zenpsy_api::fail(
                        MetricError::new(ErrorKind::UnsupportedRequest)
                            .with_metric("testkit-shared")
                            .with_message("shared sentinel"),
                    )
                });
                match shared_err {
                    Err(e)
                        if shared_err_calls == 1
                            && e.error().kind() == ErrorKind::UnsupportedRequest
                            && e.error().metric() == Some("testkit-shared")
                            && e.error().message() == Some("shared sentinel") => {}
                    _ => {
                        return Err(fail(
                            C,
                            "with_evaluation_shared consumer error was swallowed or replaced",
                        ));
                    }
                }
            }
            Err(e) if e.error().kind() == ErrorKind::UnsupportedRequest => {}
            Err(e) => {
                return Err(fail(C, format!("unexpected score_shared failure: {e:?}")));
            }
        }
    }
    Ok(())
}
/// Test a [`PrepareReference`] implementation and verify that prepared scoring
/// matches one-shot [`zenpsy_api::score`] on every supported input format.
pub fn check_prepared<M: PrepareReference>(metric: &mut M, p: &MetricProfile) -> Conformance {
    check_prepared_reference(metric, p)?;
    const C: &str = "prepared_cold_parity";
    for (domain, _) in domains(p).filter(|(_, v)| *v) {
        let r = domain.make(p.sample_size, false, false)?;
        let d = domain.make(p.sample_size, false, true)?;
        for opts in core::iter::once(EvalOpts::new()).chain(
            p.expected_primary_map
                .map(|key| EvalOpts::new().with_map(key)),
        ) {
            let cold = native(score(metric, &r.view(), &d.view(), opts), C)?;
            let mut warm = native(prepare_reference(metric, &r.view(), opts), C)?;
            let prepared = native(warm.score(&d.view(), opts), C)?;
            same(
                &snapshot(&cold, p, p.sample_size, C)?,
                &snapshot(&prepared, p, p.sample_size, C)?,
                p,
                C,
            )?;
        }
    }
    Ok(())
}
/// Test a type-erased [`DynPrepareReference`] (wrapped with
/// `Erased::new(metric).enable_sync()`), verifying both regular and `Send + Sync`
/// prepared references survive dropping the reference buffer and agree.
pub fn check_prepared_erased(metric: &dyn DynPrepareReference, p: &MetricProfile) -> Conformance {
    profile(p)?;
    const C: &str = "prepared_erased";
    for (domain, _) in domains(p).filter(|(_, v)| *v) {
        let r = domain.make(p.sample_size, false, false)?;
        let d = domain.make(p.sample_size, false, true)?;
        let mut normal = native(metric.warm_reference_erased(&r.view(), EvalOpts::new()), C)?;
        let mut synced=native(metric.warm_reference_erased_sync(&r.view(),EvalOpts::new()).ok_or_else(||fail(C,"sync capability unavailable; select enable_sync on a Send+Sync native cache"))?,C)?;
        r.poison_and_drop();
        let normal = native(normal.evaluate(&d.view(), EvalOpts::new()), C)?;
        let synced = native(synced.evaluate(&d.view(), EvalOpts::new()), C)?;
        same(
            &snapshot(&normal, p, p.sample_size, C)?,
            &snapshot(&synced, p, p.sample_size, C)?,
            p,
            C,
        )?;
    }
    Ok(())
}
fn rects(p: &MetricProfile, align: Option<u32>) -> Vec<PixelRect> {
    if !p.region_rects.is_empty() {
        return p.region_rects.clone();
    }
    let (w, h) = p.sample_size;
    let (mw, mh) = p.min_size;
    let a = align.unwrap_or(1).max(1);
    let round_up = |v: u32| v.div_ceil(a).saturating_mul(a);
    let rw = round_up(mw).min(w);
    let rh = round_up(mh).min(h);
    let rx = (w.saturating_sub(rw) / a) * a;
    let ry = (h.saturating_sub(rh) / a) * a;
    let r2w = (w - rx).min(rw);
    let r2h = (h - ry).min(rh);
    vec![
        PixelRect::new(0, 0, w, h),
        PixelRect::new(0, 0, rw, rh),
        PixelRect::new(rx, ry, r2w, r2h),
    ]
}
/// Test a [`PrepareRegion`] implementation: concurrent tile scoring across
/// threads after dropping the reference buffer, edge/overflow/too-small region
/// rejections, map grids, alignment declarations, and smaller region memory
/// estimates.
///
/// Region scores are not required to match cropping both images and cold-scoring
/// them.
pub fn check_prepare_region<M: PrepareReference>(metric: &M, p: &MetricProfile) -> Conformance
where
    M::Prepared: PrepareRegion + Sync,
{
    profile(p)?;
    const C: &str = "prepare_region";
    for (domain, _) in domains(p).filter(|(_, v)| *v) {
        let r = domain.make(p.sample_size, true, false)?;
        let d = domain.make(p.sample_size, true, true)?;
        let parent = native(prepare_reference(metric, &r.view(), EvalOpts::new()), C)?;
        let align = parent.region_alignment_pixels();
        if align == Some(0) {
            return Err(fail(C, "region_alignment_pixels() returned Some(0)"));
        }
        let rectangles = rects(p, align);
        let mut baselines = Vec::new();
        for rect in &rectangles {
            let crop = d.crop(*rect)?;
            let mut child = native(parent.prepare_region(*rect, EvalOpts::new()), C)?;
            let out = native(child.score(&crop, EvalOpts::new()), C)?;
            let base = snapshot(&out, p, (rect.width, rect.height), C)?;
            if !base.maps.is_empty() {
                return Err(fail(C, "region score-only leaked maps"));
            }
            baselines.push(base);
            if let (Some(a), Some(b)) = (
                metric.reference_memory(p.sample_size.0, p.sample_size.1),
                parent.region_memory(rect.width, rect.height),
            ) && b.persistent_bytes >= a.persistent_bytes
            {
                return Err(fail(
                    C,
                    "region memory estimate is not smaller than parent cache",
                ));
            }
            if let Some(key) = p.expected_primary_map {
                let out = native(child.score(&crop, EvalOpts::new().with_map(key)), C)?;
                let maps = snapshot(&out, p, (rect.width, rect.height), C)?;
                if !maps.maps.iter().any(|m| m.0.key() == key) {
                    return Err(fail(C, "region omitted requested map"));
                }
            }
        }
        r.poison_and_drop();
        let threaded = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..2 {
                let parent = &parent;
                let d = &d;
                let rectangles = &rectangles;
                let baselines = &baselines;
                handles.push(scope.spawn(move || -> Conformance {
                    // Exercise concurrent `&self` full-frame `score_shared` when supported.
                    match parent.score_shared(&d.view(), EvalOpts::new()) {
                        Ok(shared_out) => {
                            let _ = snapshot(&shared_out, p, p.sample_size, C)?;
                        }
                        Err(e) if e.error().kind() == ErrorKind::UnsupportedRequest => {}
                        Err(e) => {
                            return Err(fail(
                                C,
                                format!("concurrent score_shared failed unexpectedly: {e:?}"),
                            ));
                        }
                    }
                    for (rect, baseline) in rectangles.iter().zip(baselines) {
                        let mut region = native(parent.prepare_region(*rect, EvalOpts::new()), C)?;
                        let out = native(region.score(&d.crop(*rect)?, EvalOpts::new()), C)?;
                        same(
                            baseline,
                            &snapshot(&out, p, (rect.width, rect.height), C)?,
                            p,
                            C,
                        )?;
                    }
                    Ok(())
                }));
            }
            for handle in handles {
                handle
                    .join()
                    .map_err(|_| fail(C, "region worker panicked"))??;
            }
            Ok(())
        });
        threaded?;
        // When alignment > 1 is declared, misaligned interior rectangles must be rejected
        // with InvalidInput, and partial frame-edge tiles must be handled cleanly.
        if let Some(a) = align
            && a > 1
        {
            let (w, h) = p.sample_size;
            let (mw, mh) = p.min_size;
            let rw = mw.div_ceil(a).saturating_mul(a);
            let rh = mh.div_ceil(a).saturating_mul(a);
            if rw < w && rh <= h {
                expect_error(
                    parent.prepare_region(PixelRect::new(1, 0, rw, rh), EvalOpts::new()),
                    ErrorKind::InvalidInput,
                    C,
                    "misaligned region origin",
                )?;
            }
            if rw + 1 < w && rh <= h {
                expect_error(
                    parent.prepare_region(PixelRect::new(0, 0, rw + 1, rh), EvalOpts::new()),
                    ErrorKind::InvalidInput,
                    C,
                    "misaligned interior region width",
                )?;
            }
            // Verify an aligned partial tile ending off-grid at the frame edge succeeds.
            let off = (a / 2).max(1);
            let edge_w = a.saturating_add(rw).saturating_add(off);
            let edge_h = a.saturating_add(rh).saturating_add(off);
            let edge_r = domain.make((edge_w, edge_h), false, false)?;
            let edge_d = domain.make((edge_w, edge_h), false, true)?;
            let edge_parent = native(
                prepare_reference(metric, &edge_r.view(), EvalOpts::new()),
                C,
            )?;
            let edge_rect = PixelRect::new(a, a, rw + off, rh + off);
            let mut edge_region =
                native(edge_parent.prepare_region(edge_rect, EvalOpts::new()), C)?;
            let edge_out = native(
                edge_region.score(&edge_d.crop(edge_rect)?, EvalOpts::new()),
                C,
            )?;
            let _ = snapshot(&edge_out, p, (edge_rect.width, edge_rect.height), C)?;
        }
        let (w, h) = p.sample_size;
        for rect in [
            PixelRect::new(w, 0, 1, 1),
            PixelRect::new(0, h, 1, 1),
            PixelRect::new(u32::MAX, 0, 2, 1),
            PixelRect::new(0, u32::MAX, 1, 2),
        ] {
            expect_error(
                parent.prepare_region(rect, EvalOpts::new()),
                ErrorKind::DimensionMismatch,
                C,
                rect,
            )?;
        }
        for rect in [PixelRect::new(0, 0, 0, 1), PixelRect::new(0, 0, 1, 0)] {
            expect_error(
                parent.prepare_region(rect, EvalOpts::new()),
                ErrorKind::InvalidInput,
                C,
                rect,
            )?;
        }
        for (width, height) in [
            (p.min_size.0.saturating_sub(1), p.min_size.1),
            (p.min_size.0, p.min_size.1.saturating_sub(1)),
        ]
        .into_iter()
        .filter(|(w, h)| *w > 0 && *h > 0)
        {
            let rect = PixelRect::new(0, 0, width, height);
            let res = parent.prepare_region(rect, EvalOpts::new());
            let also_misaligned = align.is_some_and(|a| {
                a > 1
                    && ((!width.is_multiple_of(a) && width < w)
                        || (!height.is_multiple_of(a) && height < h))
            });
            match res {
                Err(e) if e.error().kind() == ErrorKind::TooSmall => {}
                Err(e) if also_misaligned && e.error().kind() == ErrorKind::InvalidInput => {}
                Err(e) => {
                    return Err(fail(
                        C,
                        format!("subminimum region {rect:?}: expected TooSmall, got {e:?}"),
                    ));
                }
                Ok(_) => {
                    return Err(fail(
                        C,
                        format!("subminimum region {rect:?}: expected TooSmall, got success"),
                    ));
                }
            }
        }
        for rect in &p.invalid_region_rects {
            match parent.prepare_region(*rect, EvalOpts::new()) {
                Err(e)
                    if matches!(
                        e.error().kind(),
                        ErrorKind::InvalidInput
                            | ErrorKind::DimensionMismatch
                            | ErrorKind::TooSmall
                            | ErrorKind::UnsupportedInput
                    ) => {}
                _ => {
                    return Err(fail(
                        C,
                        format!("extra invalid region was accepted or misclassified: {rect:?}"),
                    ));
                }
            }
        }
    }
    Ok(())
}
/// Convenience alias for the shared-parent region conformance suite.
pub fn check_regions<M: PrepareReference>(metric: &M, p: &MetricProfile) -> Conformance
where
    M::Prepared: PrepareRegion + Sync,
{
    check_prepare_region(metric, p)
}

/// Add one-shot parity to immutable factory checks using a caller's identically
/// configured cold operation. This avoids Clone/Send/Sync bounds or interior
/// mutation of `metric`; use [`check_prepared`] when a mutable factory is available.
pub fn check_prepared_reference_with_cold<M: PrepareReference>(
    metric: &M,
    p: &MetricProfile,
    mut cold: impl FnMut(&FrameView<'_>, &FrameView<'_>, EvalOpts<'_>) -> MetricResult<M::Output>,
) -> Conformance {
    check_prepared_reference(metric, p)?;
    const C: &str = "prepared_cold_oracle";
    for (domain, _) in domains(p).filter(|(_, v)| *v) {
        let r = domain.make(p.sample_size, false, false)?;
        let d = domain.make(p.sample_size, false, true)?;
        for opts in core::iter::once(EvalOpts::new()).chain(
            p.expected_primary_map
                .map(|key| EvalOpts::new().with_map(key)),
        ) {
            let expected = native(cold(&r.view(), &d.view(), opts), C)?;
            let mut warm = native(prepare_reference(metric, &r.view(), opts), C)?;
            let out = native(warm.score(&d.view(), opts), C)?;
            same(
                &snapshot(&expected, p, p.sample_size, C)?,
                &snapshot(&out, p, p.sample_size, C)?,
                p,
                C,
            )?;
        }
    }
    Ok(())
}

/// Compare every scalar score in `got` against `expected` within `max_abs_delta`.
fn compare_all_scores(
    got: &Snapshot,
    expected: &Snapshot,
    max_abs_delta: f64,
    check: &'static str,
    label: &str,
) -> Conformance {
    if got.scores.len() != expected.scores.len() {
        return Err(fail(
            check,
            format!(
                "{label}: score count {} != expected {}",
                got.scores.len(),
                expected.scores.len()
            ),
        ));
    }
    for ((spec_g, bits_g), (spec_e, bits_e)) in got.scores.iter().zip(&expected.scores) {
        if spec_g != spec_e {
            return Err(fail(
                check,
                format!("{label}: score descriptor {spec_g:?} != expected {spec_e:?}"),
            ));
        }
        let vg = f64::from_bits(*bits_g);
        let ve = f64::from_bits(*bits_e);
        if vg == ve {
            continue;
        }
        if !vg.is_finite() || !ve.is_finite() || (vg - ve).abs() > max_abs_delta {
            return Err(fail(
                check,
                format!(
                    "{label}: score '{}' incremental {vg} != expected {ve} (tol {max_abs_delta})",
                    spec_g.key()
                ),
            ));
        }
    }
    Ok(())
}

/// Test a [`PreparePatchSession`] / [`PatchSession`] implementation:
/// `supports_patch_session()` agreement, `patch_alignment_pixels()` validity,
/// `with_current` full-score parity, `probe_patch` read-only invariant,
/// `try_patch` rollback and callback error handling, `apply_patch` / commit
/// splice-oracle parity across ALL emitted scores within `max_abs_delta`,
/// live `score_shared` coexistence while a session is open, non-zero localized
/// single-block `rdo_score()` gradient under a competing worst-case distortion
/// elsewhere in the frame, `reset_candidate`, and invalid-patch rejection.
pub fn check_patch_session<M>(metric: &M, p: &MetricProfile, max_abs_delta: f64) -> Conformance
where
    M: PrepareReference,
    M::Prepared: PreparePatchSession,
{
    profile(p)?;
    const C: &str = "patch_session";
    let (w, h) = p.sample_size;
    let pw = (w / 2).max(1);
    let ph = (h / 2).max(1);
    let rect = PixelRect::new(w / 4, h / 4, pw, ph);

    for (domain, _) in domains(p).filter(|(_, v)| *v) {
        let r = domain.make(p.sample_size, true, false)?;
        let d = domain.make(p.sample_size, true, true)?;
        let r_view = r.view();
        let d_view = d.view();
        let mut warm = native(prepare_reference(metric, &r_view, EvalOpts::new()), C)?;
        if warm.patch_alignment_pixels() == Some(0) {
            return Err(fail(C, "patch_alignment_pixels() returned Some(0)"));
        }
        if warm.supports_patch_session() != p.supports_patch_session {
            return Err(fail(
                C,
                format!(
                    "supports_patch_session() returned {} but MetricProfile expects {} \
                     (use MetricProfile::with_supports_patch_session(false) if disabled intentionally)",
                    warm.supports_patch_session(),
                    p.supports_patch_session
                ),
            ));
        }
        if !p.supports_patch_session {
            expect_error(
                warm.prepare_patch_session(&d_view, EvalOpts::new()),
                ErrorKind::UnsupportedRequest,
                C,
                "supports_patch_session=false checked prepare_patch_session",
            )?;
            let raw_warm = native(metric.warm_reference(&r_view, EvalOpts::new()), C)?;
            expect_error(
                raw_warm.warm_patch_session(&d_view, EvalOpts::new()),
                ErrorKind::UnsupportedRequest,
                C,
                "supports_patch_session=false raw warm_patch_session",
            )?;
            continue;
        }
        let mut oracle_warm = native(prepare_reference(metric, &r_view, EvalOpts::new()), C)?;
        let base_full = native(warm.score(&d_view, EvalOpts::new()), C)?;
        let base_snap = snapshot(&base_full, p, p.sample_size, C)?;
        let base_val = f64::from_bits(base_snap.scores[0].1);

        let mut sess = native(warm.prepare_patch_session(&d_view, EvalOpts::new()), C)?;
        // Verify `&self` score_shared coexists cleanly while a patch session borrows `warm`.
        match warm.score_shared(&d_view, EvalOpts::new()) {
            Ok(shared_out) => {
                same(
                    &base_snap,
                    &snapshot(&shared_out, p, p.sample_size, C)?,
                    p,
                    C,
                )?;
            }
            Err(e) if e.error().kind() == ErrorKind::UnsupportedRequest => {}
            Err(e) => {
                return Err(fail(
                    C,
                    format!("score_shared while patch session open failed: {e:?}"),
                ));
            }
        }
        if sess.as_staged().is_some() != sess.as_staged_mut().is_some() {
            return Err(fail(
                C,
                "PatchSession::as_staged() and as_staged_mut() disagree on Some/None",
            ));
        }
        if p.is_deterministic && !sess.is_deterministic() {
            return Err(fail(
                C,
                "patch session does not advertise declared determinism",
            ));
        }

        // Current matches baseline across ALL emitted scores.
        let mut cur_snap = None;
        native(
            sess.with_current(&mut |e| {
                cur_snap = Some(snapshot_ref(e, p, p.sample_size, C));
                Ok(())
            }),
            C,
        )?;
        let cur_snap = cur_snap.ok_or_else(|| fail(C, "missing snapshot from with_current"))??;
        compare_all_scores(&cur_snap, &base_snap, max_abs_delta, C, "with_current")?;
        let cur_val = f64::from_bits(cur_snap.scores[0].1);

        // Build rect matrix clamped to `sample_size`:
        // {even interior, odd interior, right/bottom edge, 1x1 interior, full frame}.
        let clamp_rect = |x: u32, y: u32, rw: u32, rh: u32| -> PixelRect {
            let cx = x.min(w.saturating_sub(1));
            let cy = y.min(h.saturating_sub(1));
            let cw = rw.max(1).min(w - cx);
            let ch = rh.max(1).min(h - cy);
            PixelRect::new(cx, cy, cw, ch)
        };
        let rect_even = rect;
        let rect_odd = clamp_rect(7.min(w / 2), 5.min(h / 2), 13.min(w), 11.min(h));
        let rect_edge = clamp_rect(w.saturating_sub(9), h.saturating_sub(7), 9, 7);
        let rect_1x1 = clamp_rect(11.min(w - 1), 13.min(h - 1), 1, 1);
        let rect_full = PixelRect::new(0, 0, w, h);

        // Helper: verify EVERY incremental score agrees with full-frame warm recompute
        // on the spliced candidate `expected_frame`.
        let check_oracle = |warm: &mut PreparedReference<M::Prepared>,
                            expected_frame: &OwnedFrame,
                            got_snap: &Snapshot,
                            label: &str|
         -> Result<Snapshot, Failure> {
            let oracle_eval = native(warm.score(&expected_frame.view(), EvalOpts::new()), C)?;
            let oracle_snap = snapshot(&oracle_eval, p, p.sample_size, C)?;
            compare_all_scores(got_snap, &oracle_snap, max_abs_delta, C, label)?;
            Ok(oracle_snap)
        };

        // Patch from reference over `rect_even` (also tested across the full rect matrix).
        let patch_ref = native(r_view.crop(rect_even), C)?;

        // Out-of-bounds patch refused before mutation.
        let oob = PixelRect::new(w, 0, 1, 1);
        expect_error(
            sess.probe_patch(oob, &patch_ref, EvalOpts::new()),
            ErrorKind::DimensionMismatch,
            C,
            "oob patch",
        )?;

        // Verify speculative `probe_patch` against full-frame splice oracle across all 5 geometries.
        let mut probed_even_snap: Option<Snapshot> = None;
        let probe_cases: [(&str, PixelRect, bool); 5] = [
            ("even interior", rect_even, false),
            ("odd interior", rect_odd, false),
            ("right/bottom edge", rect_edge, false),
            ("1x1 interior", rect_1x1, false),
            ("full frame", rect_full, true),
        ];
        for (label, case_rect, check_improves) in probe_cases {
            let case_patch = native(r_view.crop(case_rect), C)?;
            let mut spliced = d.clone();
            spliced.splice_rect(case_rect, &r)?;
            let probed = native(sess.probe_patch(case_rect, &case_patch, EvalOpts::new()), C)?;
            let probed_snap = snapshot(&probed, p, p.sample_size, C)?;
            let probed_val = f64::from_bits(probed_snap.scores[0].1);
            check_oracle(
                &mut oracle_warm,
                &spliced,
                &probed_snap,
                &format!("probe {label} (splice oracle)"),
            )?;
            if check_improves {
                let improved = match base_snap.scores[0].0.direction() {
                    Direction::Higher => probed_val > base_val,
                    Direction::Lower => probed_val < base_val,
                    _ => true,
                };
                if !improved && (probed_val - base_val).abs() <= max_abs_delta {
                    return Err(fail(
                        C,
                        format!(
                            "probe {label} replacing candidate with reference did not improve score ({base_val} -> {probed_val})"
                        ),
                    ));
                }
            }
            if label == "even interior" {
                probed_even_snap = Some(probed_snap);
            }
            let mut after_probe = None;
            native(
                sess.with_current(&mut |e| {
                    after_probe = Some(snapshot_ref(e, p, p.sample_size, C));
                    Ok(())
                }),
                C,
            )?;
            let after_probe =
                after_probe.ok_or_else(|| fail(C, "missing with_current after probe"))??;
            if after_probe.scores != cur_snap.scores {
                return Err(fail(
                    C,
                    format!("probe_patch ({label}) mutated committed session score"),
                ));
            }
        }
        let probed_even_snap = probed_even_snap.expect("even interior case always ran");

        // Transactional rollback preserves committed state bit-for-bit.
        let mut tried_snap = None;
        let dec = native(
            sess.try_patch(rect_even, &patch_ref, EvalOpts::new(), &mut |e| {
                tried_snap = Some(snapshot_ref(e, p, p.sample_size, C));
                Ok(PatchDecision::Rollback)
            }),
            C,
        )?;
        if dec != PatchDecision::Rollback {
            return Err(fail(C, "try_patch did not return Rollback"));
        }
        let tried_snap = tried_snap.ok_or_else(|| fail(C, "missing try_patch snapshot"))??;
        compare_all_scores(
            &tried_snap,
            &probed_even_snap,
            max_abs_delta,
            C,
            "try_patch vs probe_patch",
        )?;
        let mut after_rb = None;
        native(
            sess.with_current(&mut |e| {
                after_rb = e.primary_score().map(|s| s.value);
                Ok(())
            }),
            C,
        )?;
        if after_rb.map(f64::to_bits) != Some(cur_val.to_bits()) {
            return Err(fail(C, "try_patch Rollback altered committed score"));
        }

        // Consumer error forces rollback and propagates original error.
        let err = sess.try_patch(rect_even, &patch_ref, EvalOpts::new(), &mut |_| {
            zenpsy_api::fail(
                MetricError::new(ErrorKind::UnsupportedRequest).with_message("patch-sentinel"),
            )
        });
        match err {
            Err(e)
                if e.error().kind() == ErrorKind::UnsupportedRequest
                    && e.error().message() == Some("patch-sentinel") => {}
            other => {
                return Err(fail(
                    C,
                    format!("try_patch consumer error mismatch: {other:?}"),
                ));
            }
        }
        let mut after_err = None;
        native(
            sess.with_current(&mut |e| {
                after_err = e.primary_score().map(|s| s.value);
                Ok(())
            }),
            C,
        )?;
        if after_err.map(f64::to_bits) != Some(cur_val.to_bits()) {
            return Err(fail(C, "try_patch error altered committed score"));
        }

        // 3 successive overlapping commits checked against cumulative splice oracle (no drift).
        let mut live_spliced = d.clone();
        let commit_rects = [
            ("commit 1 (even)", rect_even),
            ("commit 2 (odd overlap)", rect_odd),
            ("commit 3 (edge overlap)", rect_edge),
        ];
        for (i, (label, crect)) in commit_rects.into_iter().enumerate() {
            let cpatch = native(r_view.crop(crect), C)?;
            live_spliced.splice_rect(crect, &r)?;
            if i == 0 {
                let dec = native(
                    sess.try_patch(crect, &cpatch, EvalOpts::new(), &mut |_| {
                        Ok(PatchDecision::Commit)
                    }),
                    C,
                )?;
                if dec != PatchDecision::Commit {
                    return Err(fail(C, "try_patch did not return Commit"));
                }
                let mut committed_snap = None;
                native(
                    sess.with_current(&mut |e| {
                        committed_snap = Some(snapshot_ref(e, p, p.sample_size, C));
                        Ok(())
                    }),
                    C,
                )?;
                let committed_snap =
                    committed_snap.ok_or_else(|| fail(C, "missing committed snapshot"))??;
                compare_all_scores(
                    &committed_snap,
                    &probed_even_snap,
                    max_abs_delta,
                    C,
                    "committed vs probed",
                )?;
                check_oracle(&mut oracle_warm, &live_spliced, &committed_snap, label)?;
            } else {
                let applied = native(sess.apply_patch(crect, &cpatch, EvalOpts::new()), C)?;
                let applied_snap = snapshot(&applied, p, p.sample_size, C)?;
                check_oracle(&mut oracle_warm, &live_spliced, &applied_snap, label)?;
            }
        }

        // Reset restores baseline score across ALL scores.
        let reset = native(sess.reset_candidate(&d_view, EvalOpts::new()), C)?;
        let reset_snap = snapshot(&reset, p, p.sample_size, C)?;
        compare_all_scores(&reset_snap, &base_snap, max_abs_delta, C, "reset_candidate")?;

        // Non-zero localized single-block `rdo_score()` gradient check:
        // Put a strong competing distortion in the top-left corner and a smaller
        // distortion in a disjoint bottom-right block, then restore the bottom-right
        // block to reference pixels. Metrics whose `rdo_score()` falls into
        // `SpatialPooling::Max` suffer an exact 0.0 gradient here and fail.
        // Metrics without finite `loss()` (such as PSNR where `perfect == +inf`)
        // are compared via `value` according to `spec.direction()`.
        let mut two_zone = r.clone();
        let q_w = (w / 4).max(1);
        let q_h = (h / 4).max(1);
        let anchor_rect = PixelRect::new(0, 0, q_w, q_h);
        let local_rect = PixelRect::new(w - q_w, h - q_h, q_w, q_h);
        if anchor_rect.x + anchor_rect.width <= local_rect.x
            || anchor_rect.y + anchor_rect.height <= local_rect.y
        {
            two_zone.perturb_rect(anchor_rect, 0.25)?;
            two_zone.perturb_rect(local_rect, 0.06)?;
            let tz_base = native(sess.reset_candidate(&two_zone.view(), EvalOpts::new()), C)?;
            let tz_base_score = tz_base
                .rdo_score()
                .ok_or_else(|| fail(C, "rdo_score() returned None on two-zone baseline"))?;
            let local_patch = native(r_view.crop(local_rect), C)?;
            let tz_probed = native(
                sess.probe_patch(local_rect, &local_patch, EvalOpts::new()),
                C,
            )?;
            let tz_probed_score = tz_probed
                .rdo_score()
                .ok_or_else(|| fail(C, "rdo_score() returned None on localized probe"))?;
            if tz_base_score.spec.key() != tz_probed_score.spec.key() {
                return Err(fail(
                    C,
                    format!(
                        "rdo_score() changed key across probes ('{}' -> '{}')",
                        tz_base_score.spec.key(),
                        tz_probed_score.spec.key()
                    ),
                ));
            }
            let improved = match (tz_base_score.loss(), tz_probed_score.loss()) {
                (Some(bl), Some(pl)) => pl.partial_cmp(&bl) == Some(core::cmp::Ordering::Less),
                _ => match tz_base_score.spec.direction() {
                    Direction::Higher => {
                        tz_probed_score.value.partial_cmp(&tz_base_score.value)
                            == Some(core::cmp::Ordering::Greater)
                    }
                    Direction::Lower => {
                        tz_probed_score.value.partial_cmp(&tz_base_score.value)
                            == Some(core::cmp::Ordering::Less)
                    }
                    _ => false,
                },
            };
            if !improved {
                return Err(fail(
                    C,
                    format!(
                        "rdo_score() ('{}') had zero or reversed gradient on localized block restore \
                         while a larger error existed elsewhere (base={}, probed={}); \
                         avoid SpatialPooling::Max for rdo_score()",
                        tz_base_score.spec.key(),
                        tz_base_score.value,
                        tz_probed_score.value,
                    ),
                ));
            }
        }
        sess.release_scratch();
    }
    Ok(())
}

/// Test a [`StagedPatchSession`] implementation for full multi-candidate
/// (two or more alternatives) state-machine conformance:
/// - `supports_patch_session()` consistency and `as_staged()` / `as_staged_mut()`
///   dynamic discovery,
/// - initial `!has_staged()`, `commit_staged()` on empty returns
///   [`ErrorKind::InvalidConfig`], idempotent `discard_staged()`,
/// - 3-alternative argmin loop (`Discard` -> `KeepAsBest` -> `Discard`) preserving
///   committed state and staged candidate across interleaved read-only
///   `probe_patch`, `try_patch(Rollback)`, consumer errors, and OOB rejections,
/// - `commit_staged()` matching the splice oracle across ALL emitted scores and
///   clearing `has_staged()`,
/// - replacing a staged candidate evaluates against committed state (not on top
///   of the prior staged candidate),
/// - raw-session invalidation of `has_staged()` on `apply_patch`,
///   `try_patch(Commit)`, `reset_candidate`, and `release_scratch`.
pub fn check_staged_patch_session<M>(
    metric: &M,
    p: &MetricProfile,
    max_abs_delta: f64,
) -> Conformance
where
    M: PrepareReference,
    M::Prepared: PreparePatchSession,
    for<'a> <M::Prepared as PreparePatchSession>::Session<'a>: StagedPatchSession,
{
    profile(p)?;
    const C: &str = "staged_patch_session";
    let (w, h) = p.sample_size;
    let pw = (w / 2).max(1);
    let ph = (h / 2).max(1);
    let rect_a = PixelRect::new(0, 0, pw, ph);
    let rect_b = PixelRect::new(w - pw, h - ph, pw, ph);

    for (domain, _) in domains(p).filter(|(_, v)| *v) {
        let r = domain.make(p.sample_size, true, false)?;
        let d = domain.make(p.sample_size, true, true)?;
        let mut worse = d.clone();
        worse.perturb_rect(rect_a, 0.25)?;
        let mut mid = d.clone();
        mid.perturb_rect(rect_a, 0.12)?;

        let r_view = r.view();
        let d_view = d.view();
        let warm = native(prepare_reference(metric, &r_view, EvalOpts::new()), C)?;
        if warm.supports_patch_session() != p.supports_patch_session {
            return Err(fail(
                C,
                format!(
                    "supports_patch_session() returned {} but MetricProfile expects {}",
                    warm.supports_patch_session(),
                    p.supports_patch_session
                ),
            ));
        }
        if !p.supports_patch_session {
            expect_error(
                warm.prepare_patch_session(&d_view, EvalOpts::new()),
                ErrorKind::UnsupportedRequest,
                C,
                "supports_patch_session=false",
            )?;
            continue;
        }
        let mut oracle_warm = native(prepare_reference(metric, &r_view, EvalOpts::new()), C)?;
        let mut sess = native(warm.prepare_patch_session(&d_view, EvalOpts::new()), C)?;

        if sess.as_staged().is_none() || sess.as_staged_mut().is_none() {
            return Err(fail(
                C,
                "StagedPatchSession implementation must override PatchSession::as_staged() and as_staged_mut() to return Some(self)",
            ));
        }
        if sess.has_staged() {
            return Err(fail(C, "fresh session reported has_staged() == true"));
        }
        expect_error(
            sess.commit_staged(),
            ErrorKind::InvalidConfig,
            C,
            "commit_staged on empty session",
        )?;
        sess.discard_staged();
        if sess.has_staged() {
            return Err(fail(C, "discard_staged on empty set has_staged()"));
        }

        let read_current =
            |s: &PreparedPatchSession<<M::Prepared as PreparePatchSession>::Session<'_>>| {
                let mut snap = None;
                native(
                    s.with_current(&mut |e| {
                        snap = Some(snapshot_ref(e, p, p.sample_size, C));
                        Ok(())
                    }),
                    C,
                )?;
                snap.ok_or_else(|| fail(C, "missing snapshot from with_current"))?
            };
        let base_snap = read_current(&sess)?;

        let patch_worse = worse.crop(rect_a)?;
        let patch_best = native(r_view.crop(rect_a), C)?;
        let patch_mid = mid.crop(rect_a)?;
        let patch_b = native(r_view.crop(rect_b), C)?;

        // Candidate 1 (Discard): staged stays empty, committed unchanged.
        let dec = native(
            sess.stage_patch(rect_a, &patch_worse, EvalOpts::new(), &mut |_| {
                Ok(StageDecision::Discard)
            }),
            C,
        )?;
        if dec != StageDecision::Discard || sess.has_staged() {
            return Err(fail(C, "stage_patch Discard unexpectedly marked staged"));
        }

        // Candidate 2 (KeepAsBest): staged becomes true, committed stays unchanged.
        let mut staged_snap = None;
        let dec = native(
            sess.stage_patch(rect_a, &patch_best, EvalOpts::new(), &mut |e| {
                staged_snap = Some(snapshot_ref(e, p, p.sample_size, C));
                Ok(StageDecision::KeepAsBest)
            }),
            C,
        )?;
        let staged_snap = staged_snap.ok_or_else(|| fail(C, "missing stage_patch snapshot"))??;
        if dec != StageDecision::KeepAsBest || !sess.has_staged() {
            return Err(fail(C, "stage_patch KeepAsBest did not set has_staged()"));
        }
        if read_current(&sess)?.scores != base_snap.scores {
            return Err(fail(C, "stage_patch KeepAsBest mutated committed state"));
        }

        // Candidate 3 (Discard) must preserve previously staged Candidate 2.
        let dec = native(
            sess.stage_patch(rect_a, &patch_mid, EvalOpts::new(), &mut |_| {
                Ok(StageDecision::Discard)
            }),
            C,
        )?;
        if dec != StageDecision::Discard || !sess.has_staged() {
            return Err(fail(
                C,
                "stage_patch Discard cleared previously staged candidate",
            ));
        }

        // Interleaved read-only probe_patch & try_patch(Rollback) preserve staged best.
        let _ = native(sess.probe_patch(rect_b, &patch_b, EvalOpts::new()), C)?;
        let _ = native(
            sess.try_patch(rect_b, &patch_b, EvalOpts::new(), &mut |_| {
                Ok(PatchDecision::Rollback)
            }),
            C,
        )?;
        if !sess.has_staged() || read_current(&sess)?.scores != base_snap.scores {
            return Err(fail(
                C,
                "read-only probe/rollback altered staged or committed state",
            ));
        }

        // Consumer error & OOB admission failure preserve staged best and committed state.
        let err = sess.stage_patch(rect_a, &patch_mid, EvalOpts::new(), &mut |_| {
            zenpsy_api::fail(
                MetricError::new(ErrorKind::UnsupportedRequest).with_message("stage-sentinel"),
            )
        });
        match err {
            Err(e)
                if e.error().kind() == ErrorKind::UnsupportedRequest
                    && e.error().message() == Some("stage-sentinel") => {}
            other => {
                return Err(fail(
                    C,
                    format!("stage_patch consumer error mismatch: {other:?}"),
                ));
            }
        }
        expect_error(
            sess.stage_patch(
                PixelRect::new(w, 0, 1, 1),
                &patch_best,
                EvalOpts::new(),
                &mut |_| Ok(StageDecision::KeepAsBest),
            ),
            ErrorKind::DimensionMismatch,
            C,
            "oob stage_patch",
        )?;
        if !sess.has_staged() || read_current(&sess)?.scores != base_snap.scores {
            return Err(fail(
                C,
                "stage_patch error altered previously staged or committed state",
            ));
        }

        // Commit Candidate 2: matches observed snapshot & full-frame splice oracle across ALL scores.
        native(sess.commit_staged(), C)?;
        if sess.has_staged() {
            return Err(fail(C, "commit_staged left has_staged() == true"));
        }
        let committed_snap = read_current(&sess)?;
        compare_all_scores(
            &committed_snap,
            &staged_snap,
            max_abs_delta,
            C,
            "commit_staged vs staged",
        )?;
        let mut expected_a = d.clone();
        expected_a.splice_rect(rect_a, &r)?;
        let oracle_a = native(oracle_warm.score(&expected_a.view(), EvalOpts::new()), C)?;
        let oracle_a_snap = snapshot(&oracle_a, p, p.sample_size, C)?;
        compare_all_scores(
            &committed_snap,
            &oracle_a_snap,
            max_abs_delta,
            C,
            "commit_staged vs splice oracle A",
        )?;
        // Double-commit fails with InvalidConfig.
        expect_error(
            sess.commit_staged(),
            ErrorKind::InvalidConfig,
            C,
            "second commit_staged without re-staging",
        )?;

        // Replacing staged A with staged B evaluates B against committed baseline (not A+B!).
        let _ = native(sess.reset_candidate(&d_view, EvalOpts::new()), C)?;
        let _ = native(
            sess.stage_patch(rect_a, &patch_best, EvalOpts::new(), &mut |_| {
                Ok(StageDecision::KeepAsBest)
            }),
            C,
        )?;
        let mut staged_b_snap = None;
        let _ = native(
            sess.stage_patch(rect_b, &patch_b, EvalOpts::new(), &mut |e| {
                staged_b_snap = Some(snapshot_ref(e, p, p.sample_size, C));
                Ok(StageDecision::KeepAsBest)
            }),
            C,
        )?;
        let staged_b_snap = staged_b_snap.ok_or_else(|| fail(C, "missing staged B snapshot"))??;
        native(sess.commit_staged(), C)?;
        let mut expected_b = d.clone();
        expected_b.splice_rect(rect_b, &r)?;
        let oracle_b = native(oracle_warm.score(&expected_b.view(), EvalOpts::new()), C)?;
        let oracle_b_snap = snapshot(&oracle_b, p, p.sample_size, C)?;
        compare_all_scores(
            &staged_b_snap,
            &oracle_b_snap,
            max_abs_delta,
            C,
            "replacing staged A with B (staged vs oracle B)",
        )?;
        compare_all_scores(
            &read_current(&sess)?,
            &oracle_b_snap,
            max_abs_delta,
            C,
            "replacing staged A with B (committed vs oracle B)",
        )?;

        // Dynamic `as_staged_mut()` path works identically.
        let _ = native(sess.reset_candidate(&d_view, EvalOpts::new()), C)?;
        {
            let dyn_staged = sess
                .as_staged_mut()
                .ok_or_else(|| fail(C, "as_staged_mut() returned None"))?;
            let _ = native(
                dyn_staged.stage_patch(rect_a, &patch_best, EvalOpts::new(), &mut |_| {
                    Ok(StageDecision::KeepAsBest)
                }),
                C,
            )?;
            if !dyn_staged.has_staged() {
                return Err(fail(C, "dyn stage_patch did not set has_staged()"));
            }
            dyn_staged.discard_staged();
            if dyn_staged.has_staged() {
                return Err(fail(C, "dyn discard_staged did not clear has_staged()"));
            }
            expect_error(
                dyn_staged.commit_staged(),
                ErrorKind::InvalidConfig,
                C,
                "dyn commit_staged after discard",
            )?;
        }

        // Verify raw session (bypassing PreparedPatchSession defensive clear) clears
        // `has_staged()` on apply_patch, try_patch(Commit), reset_candidate, release_scratch.
        let raw_warm = native(metric.warm_reference(&r_view, EvalOpts::new()), C)?;
        let mut raw_sess = native(raw_warm.warm_patch_session(&d_view, EvalOpts::new()), C)?;
        let stage_raw = |s: &mut <M::Prepared as PreparePatchSession>::Session<'_>| -> Conformance {
            let _ = native(
                s.stage_patch(rect_a, &patch_best, EvalOpts::new(), &mut |_| {
                    Ok(StageDecision::KeepAsBest)
                }),
                C,
            )?;
            if !s.has_staged() {
                return Err(fail(C, "raw stage_patch did not set has_staged()"));
            }
            Ok(())
        };

        stage_raw(&mut raw_sess)?;
        let _ = native(raw_sess.apply_patch(rect_b, &patch_b, EvalOpts::new()), C)?;
        if raw_sess.has_staged() {
            return Err(fail(C, "raw apply_patch did not clear has_staged()"));
        }

        stage_raw(&mut raw_sess)?;
        let _ = native(
            raw_sess.try_patch(rect_b, &patch_b, EvalOpts::new(), &mut |_| {
                Ok(PatchDecision::Commit)
            }),
            C,
        )?;
        if raw_sess.has_staged() {
            return Err(fail(C, "raw try_patch(Commit) did not clear has_staged()"));
        }

        stage_raw(&mut raw_sess)?;
        let _ = native(raw_sess.reset_candidate(&d_view, EvalOpts::new()), C)?;
        if raw_sess.has_staged() {
            return Err(fail(C, "raw reset_candidate did not clear has_staged()"));
        }

        stage_raw(&mut raw_sess)?;
        raw_sess.release_scratch();
        if raw_sess.has_staged() {
            return Err(fail(C, "raw release_scratch did not clear has_staged()"));
        }
    }
    Ok(())
}
