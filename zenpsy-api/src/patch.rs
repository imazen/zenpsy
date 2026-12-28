//! Stateful incremental full-frame patch sessions for encoder optimization loops.
//!
//! When an encoder tests small block-level changes on a full image,
//! [`PatchSession`] keeps a live full-frame candidate against a prepared
//! reference and lets you probe, commit, or roll back rectangular patches
//! without recomputing unchanged parts of the image — while still scoring the
//! **entire frame** (including filter borders around the patch).
//!
//! For independent local tile scoring without full-frame state, see
//! [`crate::PrepareRegion`].
use crate::frame::{FrameBinding, admit_spec_query};
use crate::metric::{admit, operation, validate, validate_output};
use crate::resource::{FrameSpec, OperationKind, ResourcePlan, ResourceQuery};
use crate::{
    ErrorKind, EvalOpts, Evaluation, EvaluationRef, FrameView, MetricError, MetricResult,
    PreparedReference, ReferenceMemory, WarmReference, fail,
};
use whereat::ResultAtExt as _;
use zenpixels::PixelRect;

/// Decision returned by a transactional [`PatchSession::try_patch`] callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchDecision {
    /// Commit the evaluated patch into the live candidate state.
    Commit,
    /// Discard the evaluated patch and keep the previously committed state intact.
    Rollback,
}

/// Decision returned by a [`StagedPatchSession::stage_patch`] callback when
/// choosing among two or more alternative patches for a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageDecision {
    /// Save this patch as the one [`StagedPatchSession::commit_staged`] will
    /// apply, replacing any patch saved earlier without changing committed
    /// state. The session does not compare scores; your callback decides which
    /// candidate is best.
    KeepAsBest,
    /// Discard this evaluated patch and keep both committed state and any
    /// previously saved staged patch intact.
    Discard,
}

/// Optional extension on a prepared reference for creating incremental
/// full-frame [`PatchSession`]s.
///
/// **Callers** start a session via [`PreparedReference::prepare_patch_session`].
/// If a region returned by [`PreparedReference::prepare_region`] also
/// implements `PreparePatchSession`, region-scoped patch sessions work the same
/// way.
pub trait PreparePatchSession: WarmReference {
    /// Mutable incremental session borrowing immutable parent reference state.
    type Session<'a>: PatchSession<Output = Self::Output>
    where
        Self: 'a;

    /// Whether this prepared reference supports creating a [`PatchSession`]
    /// for its active configuration or profile.
    ///
    /// Defaults to `true`. Metrics whose prepared reference implements
    /// `PreparePatchSession` statically but only supports patch sessions on a
    /// subset of runtime profiles or configurations should return `false` here
    /// and refuse [`Self::warm_patch_session`] with
    /// [`ErrorKind::UnsupportedRequest`], allowing encoders to fail fast before
    /// converting baseline frames.
    fn supports_patch_session(&self) -> bool {
        true
    }

    /// Persistent candidate-state and transient patch-scratch bytes for this
    /// prepared reference, if known.
    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        None
    }

    /// Advisory spatial influence radius (in pixels) around a modified patch
    /// beyond which pixel changes have negligible effect on local windowed
    /// evaluations, if known. `None` means unknown or global.
    fn patch_halo_pixels(&self) -> Option<u32> {
        None
    }

    /// Advisory patch coordinate and dimension alignment in pixels for best
    /// performance (for example `Some(16)` for 16×16 tile-cached engines,
    /// `Some(1)` for arbitrary pixel rects, or `None` when unspecified).
    ///
    /// Patches aligned to this many pixels are fastest; unaligned in-bounds
    /// patches are still accepted (subsampled planar inputs still enforce
    /// chroma-grid alignment regardless).
    fn patch_alignment_pixels(&self) -> Option<u32> {
        None
    }

    /// Pre-allocation resource plan for [`Self::warm_patch_session`].
    ///
    /// `retained` reports committed candidate state owned by the session,
    /// excluding the parent reference cache already charged by
    /// [`crate::PrepareReference::plan_prepare`].
    fn plan_patch_session(&self, _query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        Ok(ResourcePlan::unknown(OperationKind::PreparePatchSession))
    }

    /// Native session initialization hook; checked callers use
    /// [`PreparedReference::prepare_patch_session`].
    fn warm_patch_session<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>>;
}

/// Live full-frame candidate evaluator for testing and applying rectangular
/// patches incrementally.
///
/// **Callers** normally use [`PreparedPatchSession`], which checks patch
/// rectangles, formats, and outputs on every call:
/// - [`Self::probe_patch`] / [`Self::with_probe_patch`] — test a patch without
///   changing committed state.
/// - [`Self::apply_patch`] / [`Self::with_apply_patch`] — commit a patch.
/// - [`Self::try_patch`] — evaluate a patch and return [`PatchDecision::Commit`]
///   or [`PatchDecision::Rollback`] in one step.
/// - [`Self::reset_candidate`] — replace the whole candidate while reusing buffers.
///
/// Errors or [`PatchDecision::Rollback`] must leave committed state intact
/// (except when a caller's own consumer closure returns `Err` inside
/// [`Self::with_apply_patch`] after the native commit has already run; use
/// [`Self::try_patch`] when the decision can fail).
///
/// # Guidance for implementers
///
/// - Accumulate running full-frame totals in `f64` so single-block
///   `probe - current` deltas stay accurate on large images.
/// - Override [`Self::try_patch`] if your engine updates in place with undo,
///   avoiding the 2× probe-then-apply work of the default implementation.
pub trait PatchSession {
    /// Same native assessment as the corresponding metric.
    type Output: Evaluation;

    /// Whether repeated identical sequences produce bit-identical results.
    fn is_deterministic(&self) -> bool {
        false
    }

    /// Release transient patch scratch without discarding committed state.
    ///
    /// If this session also implements [`StagedPatchSession`], releasing
    /// transient scratch clears any saved staged candidate
    /// (`has_staged()` becomes `false`) while preserving committed state.
    fn release_scratch(&mut self) {}

    /// Pre-allocation resource plan for probing or applying a dirty rectangle
    /// at `region` against this live patch session.
    ///
    /// `retained` must be zero so committed session state is not double-counted.
    fn plan_patch(
        &self,
        region: PixelRect,
        _query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        Ok(ResourcePlan::unknown(OperationKind::PatchProbe { region }))
    }

    /// Borrow the current committed full-frame evaluation without recomputing.
    /// Invoke `consumer` exactly once on success.
    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()>;

    /// Replace the entire live candidate with `baseline`, reusing allocated
    /// pyramid/state buffers where possible, and return the new full-frame
    /// evaluation.
    fn reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output>;

    /// Speculatively evaluate replacing `region` with `patch` without mutating
    /// committed candidate state, returning the full-frame evaluation.
    fn probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output>;

    /// Lending form of [`Self::probe_patch`]. The default delegates to
    /// `probe_patch`; native overrides can avoid per-probe output allocations.
    fn with_probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let out = self.probe_patch(region, patch, opts)?;
        consumer(&EvaluationRef::new(&out))
    }

    /// Commit replacing `region` with `patch` into the live candidate state and
    /// return the updated full-frame evaluation.
    fn apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output>;

    /// Lending form of [`Self::apply_patch`]. The default delegates to
    /// `apply_patch`; native overrides can avoid per-commit output allocations.
    ///
    /// If `consumer` returns `Err(_)`, the patch may already be committed into
    /// live state; use [`Self::try_patch`] when the accept/reject decision can
    /// fail.
    fn with_apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let out = self.apply_patch(region, patch, opts)?;
        consumer(&EvaluationRef::new(&out))
    }

    /// Transactionally evaluate one alternative `patch` at `region` against
    /// the current committed pixels and let `decide` choose
    /// [`PatchDecision::Commit`] or [`PatchDecision::Rollback`].
    ///
    /// Use this to accept or reject one alternative to the current pixels. For
    /// choosing among two or more alternatives without recomputing the winner,
    /// see [`StagedPatchSession`].
    ///
    /// - Read-only probe engines use the default (`with_probe_patch`, followed
    ///   by `with_apply_patch` only on `Commit`).
    /// - In-place checkpoint engines override this to update once in place and
    ///   keep the state on `Commit` or roll back on `Rollback` / error (zero
    ///   recomputation on commit).
    ///
    /// Returning `Err(_)` from `decide` must roll back to the previously
    /// committed state.
    fn try_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<PatchDecision>,
    ) -> MetricResult<PatchDecision> {
        let mut decision = PatchDecision::Rollback;
        self.with_probe_patch(region, patch, opts, &mut |eval| {
            decision = decide(eval)?;
            Ok(())
        })?;
        if decision == PatchDecision::Commit {
            self.with_apply_patch(region, patch, opts, &mut |_| Ok(()))?;
        }
        Ok(decision)
    }

    /// Optional shared access to multi-candidate staging support
    /// ([`StagedPatchSession`]), if implemented by this session.
    ///
    /// Implementations of [`StagedPatchSession`] must override **both**
    /// `as_staged` and [`Self::as_staged_mut`] to return `Some(self)` so
    /// generic callers bound only to [`PreparePatchSession`] (or holding
    /// [`crate::DynPatchSession`]) can compare two or more alternatives and
    /// commit the winner without recomputing it.
    fn as_staged(&self) -> Option<&dyn StagedPatchSession<Output = Self::Output>> {
        None
    }

    /// Optional mutable access to multi-candidate staging support
    /// ([`StagedPatchSession`]), if implemented by this session.
    ///
    /// Checked callers holding [`PreparedPatchSession`] automatically get
    /// validated staging through [`PreparedPatchSession::as_staged_mut`].
    fn as_staged_mut(&mut self) -> Option<&mut dyn StagedPatchSession<Output = Self::Output>> {
        None
    }
}

/// Optional extension of [`PatchSession`] for choosing the best of two or more
/// alternative patches for a block without recomputing the winner on commit.
///
/// While [`PatchSession::try_patch`] avoids a second evaluation when testing
/// **one** alternative against the current pixels, encoders searching multiple
/// alternatives for a block (for example 3–12 filter or quantization modes)
/// cannot decide until every alternative has been evaluated.
/// `StagedPatchSession` saves the chosen candidate in reusable session scratch
/// so [`Self::commit_staged`] applies it in place without recomputing or
/// allocating per probe.
///
/// # Example: choosing the cheapest alternative (with fallback)
///
/// ```
/// use zenpsy_api::zenpixels::PixelRect;
/// use zenpsy_api::{
///     ErrorKind, EvalOpts, EvaluationRef, FrameView, MetricError, MetricResult, PatchSession,
///     PreparedPatchSession, StageDecision, fail,
/// };
///
/// /// Try each alternative for `block` and commit the cheapest.
/// /// Returns `None` if the current pixels were already cheapest.
/// fn choose_patch<S: PatchSession>(
///     session: &mut PreparedPatchSession<S>,
///     block: PixelRect,
///     candidates: &[(FrameView<'_>, f64)], // (patch pixels, rate bits)
///     current_bits: f64,
///     lambda: f64,
///     opts: EvalOpts<'_>,
/// ) -> MetricResult<Option<usize>> {
///     let cost = |eval: &EvaluationRef<'_>, bits: f64| match eval.rdo_score().and_then(|s| s.loss()) {
///         Some(loss) => Ok(loss + lambda * bits),
///         None => fail(MetricError::new(ErrorKind::UnsupportedRequest)),
///     };
///     // Include the current committed pixels in the comparison.
///     let mut best_cost = f64::INFINITY;
///     let mut winner = None;
///     session.with_current(&mut |eval| {
///         best_cost = cost(eval, current_bits)?;
///         Ok(())
///     })?;
///
///     if let Some(staged) = session.as_staged_mut() {
///         staged.discard_staged(); // drop any leftover from a prior block
///         for (i, (patch, bits)) in candidates.iter().enumerate() {
///             staged.stage_patch(block, patch, opts, &mut |eval| {
///                 let c = cost(eval, *bits)?;
///                 if c < best_cost {
///                     best_cost = c;
///                     winner = Some(i);
///                     Ok(StageDecision::KeepAsBest)
///                 } else {
///                     Ok(StageDecision::Discard)
///                 }
///             })?;
///         }
///         if winner.is_some() {
///             staged.commit_staged()?; // no second evaluation
///         }
///     } else {
///         // Metrics without staging evaluate the winner a second time on apply.
///         for (i, (patch, bits)) in candidates.iter().enumerate() {
///             session.with_probe_patch(block, patch, opts, &mut |eval| {
///                 let c = cost(eval, *bits)?;
///                 if c < best_cost {
///                     best_cost = c;
///                     winner = Some(i);
///                 }
///                 Ok(())
///             })?;
///         }
///         if let Some(i) = winner {
///             session.with_apply_patch(block, &candidates[i].0, opts, &mut |_| Ok(()))?;
///         }
///     }
///     Ok(winner)
/// }
/// ```
///
/// # State-machine invariants
///
/// A session has a single optional staged slot tracked by [`Self::has_staged`]:
///
/// 1. **Initial state:** A freshly created session starts with
///    `has_staged() == false`.
/// 2. **Dynamic discovery:** Every `StagedPatchSession` implementation must
///    override both [`PatchSession::as_staged`] and
///    [`PatchSession::as_staged_mut`] to return `Some(self)`.
/// 3. **Baseline comparison:** Every [`Self::stage_patch`] call evaluates
///    `patch` at `region` against the **committed** candidate state (never on
///    top of a previously staged candidate) and never mutates committed state.
/// 4. **Staging decisions & errors:**
///    - [`StageDecision::KeepAsBest`] saves this candidate as the staged best
///      (replacing any previously staged candidate and its rectangle);
///      `has_staged()` becomes `true`. The session does not compare scores;
///      the callback decides which candidate wins.
///    - [`StageDecision::Discard`] leaves both committed state and any
///      previously staged candidate intact.
///    - Any error (invalid bounds/input, metric failure, invalid output, or
///      callback `Err(_)`) must leave both committed state and any previously
///      staged candidate intact and propagate the original error.
/// 5. **Committing & discarding:**
///    - [`Self::commit_staged`] commits the staged best into the live committed
///      state (in-place copy/swap; cannot be cancelled) and sets `has_staged()`
///      to `false`, so [`PatchSession::with_current`] immediately reflects the
///      committed candidate. Calling `commit_staged()` when `!has_staged()`
///      must return `Err(ErrorKind::InvalidConfig)` without mutating committed
///      state. If `commit_staged()` fails, committed state must remain
///      unchanged and `has_staged()` becomes `false`.
///    - [`Self::discard_staged`] clears any staged candidate (`has_staged()`
///      becomes `false`) without modifying committed state (no-op when empty).
/// 6. **Interaction with [`PatchSession`] methods:**
///    - Read-only calls ([`PatchSession::with_current`],
///      [`PatchSession::probe_patch`], [`PatchSession::with_probe_patch`], and
///      [`PatchSession::try_patch`] returning [`PatchDecision::Rollback`] or an
///      error) must preserve both committed state and any staged candidate.
///    - Any mutation of committed state ([`PatchSession::apply_patch`],
///      [`PatchSession::with_apply_patch`], [`PatchSession::try_patch`]
///      returning [`PatchDecision::Commit`], or [`PatchSession::reset_candidate`])
///      must invalidate any previously staged candidate (`has_staged()` becomes
///      `false`) so a stale candidate computed against an older baseline can
///      never be committed.
///    - [`PatchSession::release_scratch`] frees transient scratch and must set
///      `has_staged()` to `false` while preserving committed state.
pub trait StagedPatchSession: PatchSession {
    /// Whether a staged candidate is currently saved and ready for
    /// [`Self::commit_staged`].
    fn has_staged(&self) -> bool;

    /// Speculatively evaluate replacing `region` with `patch` against the
    /// committed state without mutating committed state, and let `decide`
    /// choose [`StageDecision::KeepAsBest`] or [`StageDecision::Discard`].
    ///
    /// Returning `Err(_)` from `decide` discards the evaluated patch, preserves
    /// committed state and any previously staged candidate, and propagates the
    /// error unchanged.
    fn stage_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<StageDecision>,
    ) -> MetricResult<StageDecision>;

    /// Commit the currently staged candidate into live committed state without
    /// recomputing, and clear the staged slot (`has_staged()` becomes `false`).
    ///
    /// Committing is an in-place state transfer and cannot be cancelled.
    /// Returns [`ErrorKind::InvalidConfig`] when `!self.has_staged()`.
    fn commit_staged(&mut self) -> MetricResult<()>;

    /// Discard any currently staged candidate without modifying committed state
    /// (no-op when `!self.has_staged()`).
    fn discard_staged(&mut self);
}

#[track_caller]
fn checked_stage_patch_impl<O: Evaluation>(
    binding: &FrameBinding,
    staged: &mut dyn StagedPatchSession<Output = O>,
    region: PixelRect,
    patch: &FrameView<'_>,
    opts: EvalOpts<'_>,
    decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<StageDecision>,
) -> MetricResult<StageDecision> {
    binding.admit_patch(region, patch, opts)?;
    let size = binding.size();
    let mut calls = 0usize;
    let mut callback_error = None;
    let mut chosen = StageDecision::Discard;
    let result = staged.stage_patch(region, patch, opts, &mut |view| {
        calls += 1;
        if calls != 1 {
            callback_error = Some(whereat::at(MetricError::new(ErrorKind::Internal)));
            return Ok(StageDecision::Discard);
        }
        match validate(view, opts, size).and_then(|()| decide(view)) {
            Ok(decision) => {
                chosen = decision;
                Ok(decision)
            }
            Err(e) => {
                callback_error = Some(e);
                Ok(StageDecision::Discard)
            }
        }
    });
    if let Some(e) = callback_error {
        return Err(e);
    }
    let returned = result.at()?;
    if calls != 1 || returned != chosen {
        return fail(MetricError::new(ErrorKind::Internal));
    }
    if returned == StageDecision::KeepAsBest && !staged.has_staged() {
        return fail(
            MetricError::new(ErrorKind::Internal)
                .with_message("stage_patch KeepAsBest did not save staged candidate"),
        );
    }
    Ok(returned)
}

#[track_caller]
fn checked_commit_staged_impl<O: Evaluation>(
    staged: &mut dyn StagedPatchSession<Output = O>,
) -> MetricResult<()> {
    if !staged.has_staged() {
        return fail(
            MetricError::new(ErrorKind::InvalidConfig).with_message("no staged patch to commit"),
        );
    }
    let res = staged.commit_staged().at();
    if let Err(e) = res {
        if staged.has_staged() {
            staged.discard_staged();
        }
        return Err(e);
    }
    if staged.has_staged() {
        return fail(
            MetricError::new(ErrorKind::Internal)
                .with_message("commit_staged did not clear staged slot"),
        );
    }
    Ok(())
}

struct CheckedPatchInner<S> {
    binding: FrameBinding,
    inner: S,
}

impl<S: PatchSession> CheckedPatchInner<S> {
    fn clear_stale_staged(&mut self) {
        if let Some(staged) = self.inner.as_staged_mut()
            && staged.has_staged()
        {
            staged.discard_staged();
        }
    }

    #[track_caller]
    fn checked_with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let mut calls = 0usize;
        let mut callback_error = None;
        let result = self.inner.with_current(&mut |view| {
            calls += 1;
            if calls != 1 {
                return fail(MetricError::new(ErrorKind::Internal));
            }
            let r = validate_output(view, EvalOpts::new(), self.binding.size())
                .and_then(|()| consumer(view));
            if let Err(e) = r {
                callback_error = Some(e);
                return fail(MetricError::new(ErrorKind::Internal));
            }
            Ok(())
        });
        if let Some(e) = callback_error {
            return Err(e);
        }
        result.at()?;
        if calls != 1 {
            return fail(MetricError::new(ErrorKind::Internal));
        }
        Ok(())
    }

    #[track_caller]
    fn checked_reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<S::Output> {
        operation(opts, "reset patch session", |opts| {
            admit(baseline, opts)?;
            self.binding.admit(baseline)?;
            let out_res = self.inner.reset_candidate(baseline, opts).at();
            self.clear_stale_staged();
            let out = out_res?;
            // Native reset already updated live candidate state; validate output
            // without a post-commit cancellation checkpoint.
            validate_output(&EvaluationRef::new(&out), opts, self.binding.size())?;
            Ok(out)
        })
    }

    #[track_caller]
    fn checked_probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<S::Output> {
        self.binding.admit_patch(region, patch, opts)?;
        let out = self.inner.probe_patch(region, patch, opts).at()?;
        validate(&EvaluationRef::new(&out), opts, self.binding.size())?;
        Ok(out)
    }

    #[track_caller]
    fn checked_with_probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        self.binding.admit_patch(region, patch, opts)?;
        let mut calls = 0usize;
        let mut callback_error = None;
        let result = self
            .inner
            .with_probe_patch(region, patch, opts, &mut |view| {
                calls += 1;
                if calls != 1 {
                    return fail(MetricError::new(ErrorKind::Internal));
                }
                let r = validate(view, opts, self.binding.size()).and_then(|()| consumer(view));
                if let Err(e) = r {
                    callback_error = Some(e);
                    return fail(MetricError::new(ErrorKind::Internal));
                }
                Ok(())
            });
        if let Some(e) = callback_error {
            return Err(e);
        }
        result.at()?;
        if calls != 1 {
            return fail(MetricError::new(ErrorKind::Internal));
        }
        Ok(())
    }

    #[track_caller]
    fn checked_apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<S::Output> {
        self.binding.admit_patch(region, patch, opts)?;
        let out_res = self.inner.apply_patch(region, patch, opts).at();
        self.clear_stale_staged();
        let out = out_res?;
        // Native apply already mutated live candidate state; validate output
        // without a post-commit cancellation checkpoint.
        validate_output(&EvaluationRef::new(&out), opts, self.binding.size())?;
        Ok(out)
    }

    #[track_caller]
    fn checked_with_apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        self.binding.admit_patch(region, patch, opts)?;
        let mut calls = 0usize;
        let mut callback_error = None;
        let result = self
            .inner
            .with_apply_patch(region, patch, opts, &mut |view| {
                calls += 1;
                if calls != 1 {
                    return fail(MetricError::new(ErrorKind::Internal));
                }
                let r =
                    validate_output(view, opts, self.binding.size()).and_then(|()| consumer(view));
                if let Err(e) = r {
                    callback_error = Some(e);
                    return fail(MetricError::new(ErrorKind::Internal));
                }
                Ok(())
            });
        self.clear_stale_staged();
        if let Some(e) = callback_error {
            return Err(e);
        }
        result.at()?;
        if calls != 1 {
            return fail(MetricError::new(ErrorKind::Internal));
        }
        Ok(())
    }

    #[track_caller]
    fn checked_try_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<PatchDecision>,
    ) -> MetricResult<PatchDecision> {
        self.binding.admit_patch(region, patch, opts)?;
        let mut calls = 0usize;
        let mut callback_error = None;
        let mut chosen = PatchDecision::Rollback;
        let result = self.inner.try_patch(region, patch, opts, &mut |view| {
            calls += 1;
            if calls != 1 {
                callback_error = Some(whereat::at(MetricError::new(ErrorKind::Internal)));
                return Ok(PatchDecision::Rollback);
            }
            match validate(view, opts, self.binding.size()).and_then(|()| decide(view)) {
                Ok(decision) => {
                    chosen = decision;
                    Ok(decision)
                }
                Err(e) => {
                    callback_error = Some(e);
                    Ok(PatchDecision::Rollback)
                }
            }
        });
        if let Some(e) = callback_error {
            return Err(e);
        }
        let returned = result.at()?;
        if calls != 1 || returned != chosen {
            return fail(MetricError::new(ErrorKind::Internal));
        }
        if returned == PatchDecision::Commit {
            self.clear_stale_staged();
        }
        Ok(returned)
    }

    #[track_caller]
    fn checked_stage_patch_via_dyn(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<StageDecision>,
    ) -> MetricResult<StageDecision> {
        let Some(staged) = self.inner.as_staged_mut() else {
            return fail(MetricError::new(ErrorKind::UnsupportedRequest));
        };
        checked_stage_patch_impl(&self.binding, staged, region, patch, opts, decide)
    }

    #[track_caller]
    fn checked_commit_staged_via_dyn(&mut self) -> MetricResult<()> {
        let Some(staged) = self.inner.as_staged_mut() else {
            return fail(MetricError::new(ErrorKind::UnsupportedRequest));
        };
        checked_commit_staged_impl(staged)
    }
}

impl<S: PatchSession> PatchSession for CheckedPatchInner<S> {
    type Output = S::Output;
    fn is_deterministic(&self) -> bool {
        self.inner.is_deterministic()
    }
    fn release_scratch(&mut self) {
        self.inner.release_scratch();
        self.clear_stale_staged();
    }
    fn plan_patch(
        &self,
        region: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        self.binding.admit_patch_query(region, query)?;
        self.inner.plan_patch(region, query).at()
    }
    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        self.checked_with_current(consumer)
    }
    fn reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.checked_reset_candidate(baseline, opts)
    }
    fn probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.checked_probe_patch(region, patch, opts)
    }
    fn with_probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        self.checked_with_probe_patch(region, patch, opts, consumer)
    }
    fn apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.checked_apply_patch(region, patch, opts)
    }
    fn with_apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        self.checked_with_apply_patch(region, patch, opts, consumer)
    }
    fn try_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<PatchDecision>,
    ) -> MetricResult<PatchDecision> {
        self.checked_try_patch(region, patch, opts, decide)
    }
    fn as_staged(&self) -> Option<&dyn StagedPatchSession<Output = Self::Output>> {
        self.inner
            .as_staged()
            .map(|_| self as &dyn StagedPatchSession<Output = Self::Output>)
    }
    fn as_staged_mut(&mut self) -> Option<&mut dyn StagedPatchSession<Output = Self::Output>> {
        if self.inner.as_staged().is_some() && self.inner.as_staged_mut().is_some() {
            Some(self)
        } else {
            None
        }
    }
}

impl<S: PatchSession> StagedPatchSession for CheckedPatchInner<S> {
    fn has_staged(&self) -> bool {
        self.inner
            .as_staged()
            .is_some_and(StagedPatchSession::has_staged)
    }
    fn stage_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<StageDecision>,
    ) -> MetricResult<StageDecision> {
        self.checked_stage_patch_via_dyn(region, patch, opts, decide)
    }
    fn commit_staged(&mut self) -> MetricResult<()> {
        self.checked_commit_staged_via_dyn()
    }
    fn discard_staged(&mut self) {
        if let Some(staged) = self.inner.as_staged_mut() {
            staged.discard_staged();
        }
    }
}

/// Checked incremental patch session returned by
/// [`PreparedReference::prepare_patch_session`].
///
/// Validates patch bounds, pixel format, subsampling alignment, and returned
/// full-frame evaluations with zero wrapper heap allocations on hot probe,
/// commit, `try_patch`, and [`StagedPatchSession`] calls.
pub struct PreparedPatchSession<S> {
    checked: CheckedPatchInner<S>,
}

impl<S: PatchSession> PreparedPatchSession<S> {
    /// Bound full-frame dimensions in storage pixels.
    pub fn size(&self) -> (u32, u32) {
        self.checked.binding.size()
    }

    /// Pre-allocation [`FrameSpec`] describing the bound full frame.
    pub fn bound_frame_spec(&self) -> FrameSpec {
        self.checked.binding.to_frame_spec()
    }

    /// Pre-allocation resource plan for probing or applying a patch at `region`,
    /// checking bounds, subsampling alignment, and query limits first.
    #[track_caller]
    pub fn plan_patch(
        &self,
        region: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        self.checked.plan_patch(region, query)
    }

    /// Whether repeated identical sequences produce bit-identical results.
    pub fn is_deterministic(&self) -> bool {
        self.checked.is_deterministic()
    }

    /// Release transient patch scratch without discarding committed state.
    pub fn release_scratch(&mut self) {
        self.checked.release_scratch()
    }

    /// Borrow the current committed full-frame evaluation without recomputing
    /// or allocating in wrapper validation.
    #[track_caller]
    pub fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        self.checked.checked_with_current(consumer)
    }

    /// Replace the entire live candidate with `baseline` after checking its
    /// binding and validating the returned full-frame evaluation.
    #[track_caller]
    pub fn reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<S::Output> {
        self.checked.checked_reset_candidate(baseline, opts)
    }

    /// Speculatively evaluate replacing `region` with `patch` without mutating
    /// committed state. Performs zero wrapper heap allocations.
    #[track_caller]
    pub fn probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<S::Output> {
        self.checked.checked_probe_patch(region, patch, opts)
    }

    /// Lending form of [`Self::probe_patch`], checking patch binding,
    /// full-frame output validity, exactly-once callback invocation, and
    /// cancellation with zero wrapper heap allocations.
    #[track_caller]
    pub fn with_probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        self.checked
            .checked_with_probe_patch(region, patch, opts, consumer)
    }

    /// Commit replacing `region` with `patch` into the live candidate state.
    /// Performs zero wrapper heap allocations.
    #[track_caller]
    pub fn apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<S::Output> {
        self.checked.checked_apply_patch(region, patch, opts)
    }

    /// Lending form of [`Self::apply_patch`], checking patch binding,
    /// full-frame output validity, exactly-once callback invocation, and
    /// cancellation with zero wrapper heap allocations.
    #[track_caller]
    pub fn with_apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        self.checked
            .checked_with_apply_patch(region, patch, opts, consumer)
    }

    /// Transactionally evaluate `patch` at `region` and let `decide` choose
    /// [`PatchDecision::Commit`] or [`PatchDecision::Rollback`]. Validation
    /// failures or consumer errors force rollback and propagate the original
    /// error with zero wrapper heap allocations.
    #[track_caller]
    pub fn try_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<PatchDecision>,
    ) -> MetricResult<PatchDecision> {
        self.checked.checked_try_patch(region, patch, opts, decide)
    }

    /// Checked shared access to [`StagedPatchSession`] if the underlying
    /// session supports staging two or more alternatives.
    ///
    /// To branch on staging support before calling staging methods, prefer
    /// `if let Some(staged) = session.as_staged_mut()` — `as_staged()` only
    /// borrows `&self` and cannot verify that the underlying session also
    /// overrode [`PatchSession::as_staged_mut`].
    pub fn as_staged(&self) -> Option<&dyn StagedPatchSession<Output = S::Output>> {
        self.checked.as_staged()
    }

    /// Checked mutable access to [`StagedPatchSession`] if the underlying
    /// session supports staging two or more alternatives. All patch bounds,
    /// formats, outputs, and state-machine invariants remain validated with
    /// zero wrapper heap allocations.
    pub fn as_staged_mut(&mut self) -> Option<&mut dyn StagedPatchSession<Output = S::Output>> {
        self.checked.as_staged_mut()
    }
}

impl<S: StagedPatchSession> PreparedPatchSession<S> {
    /// Whether a staged candidate is currently saved and ready to commit.
    pub fn has_staged(&self) -> bool {
        self.checked.inner.has_staged()
    }

    /// Checked multi-candidate staging: evaluates `patch` at `region` against
    /// committed state without mutating it, validates outputs, and lets
    /// `decide` return [`StageDecision::KeepAsBest`] or
    /// [`StageDecision::Discard`]. Performs zero wrapper heap allocations.
    #[track_caller]
    pub fn stage_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<StageDecision>,
    ) -> MetricResult<StageDecision> {
        checked_stage_patch_impl(
            &self.checked.binding,
            &mut self.checked.inner,
            region,
            patch,
            opts,
            decide,
        )
    }

    /// Commit the currently staged candidate into live committed state with
    /// zero wrapper heap allocations. Returns [`ErrorKind::InvalidConfig`] if
    /// no candidate is staged.
    #[track_caller]
    pub fn commit_staged(&mut self) -> MetricResult<()> {
        checked_commit_staged_impl(&mut self.checked.inner)
    }

    /// Discard any currently staged candidate without modifying committed state.
    pub fn discard_staged(&mut self) {
        self.checked.inner.discard_staged()
    }
}

impl<S: PatchSession> PatchSession for PreparedPatchSession<S> {
    type Output = S::Output;
    fn is_deterministic(&self) -> bool {
        Self::is_deterministic(self)
    }
    fn release_scratch(&mut self) {
        Self::release_scratch(self)
    }
    fn plan_patch(
        &self,
        region: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        Self::plan_patch(self, region, query)
    }
    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        Self::with_current(self, consumer)
    }
    fn reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        Self::reset_candidate(self, baseline, opts)
    }
    fn probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        Self::probe_patch(self, region, patch, opts)
    }
    fn with_probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        Self::with_probe_patch(self, region, patch, opts, consumer)
    }
    fn apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        Self::apply_patch(self, region, patch, opts)
    }
    fn with_apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        Self::with_apply_patch(self, region, patch, opts, consumer)
    }
    fn try_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<PatchDecision>,
    ) -> MetricResult<PatchDecision> {
        Self::try_patch(self, region, patch, opts, decide)
    }
    fn as_staged(&self) -> Option<&dyn StagedPatchSession<Output = Self::Output>> {
        Self::as_staged(self)
    }
    fn as_staged_mut(&mut self) -> Option<&mut dyn StagedPatchSession<Output = Self::Output>> {
        Self::as_staged_mut(self)
    }
}

impl<S: StagedPatchSession> StagedPatchSession for PreparedPatchSession<S> {
    fn has_staged(&self) -> bool {
        Self::has_staged(self)
    }
    fn stage_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<StageDecision>,
    ) -> MetricResult<StageDecision> {
        Self::stage_patch(self, region, patch, opts, decide)
    }
    fn commit_staged(&mut self) -> MetricResult<()> {
        Self::commit_staged(self)
    }
    fn discard_staged(&mut self) {
        Self::discard_staged(self)
    }
}

impl<P: PreparePatchSession> PreparedReference<P> {
    /// Whether this prepared reference supports creating a [`PatchSession`]
    /// for its active configuration or profile.
    pub fn supports_patch_session(&self) -> bool {
        self.inner().supports_patch_session()
    }

    /// Persistent candidate-state and patch-scratch bytes for this reference,
    /// if known.
    pub fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        self.inner().patch_session_memory()
    }

    /// Advisory spatial influence radius around a modified patch, if known.
    pub fn patch_halo_pixels(&self) -> Option<u32> {
        self.inner().patch_halo_pixels()
    }

    /// Advisory patch coordinate/dimension alignment in pixels for best
    /// performance, if declared by the underlying [`PreparePatchSession`].
    pub fn patch_alignment_pixels(&self) -> Option<u32> {
        self.inner().patch_alignment_pixels()
    }

    /// Pre-allocation resource plan for [`Self::prepare_patch_session`],
    /// checking the baseline descriptor against the bound reference first.
    #[track_caller]
    pub fn plan_patch_session(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let base = query.effective_candidate();
        admit_spec_query(base, query)?;
        self.binding().admit_spec(base)?;
        self.inner().plan_patch_session(query).at()
    }

    /// Start a checked incremental patch session initialized from `baseline`.
    ///
    /// Fails fast with [`ErrorKind::UnsupportedRequest`] if
    /// [`Self::supports_patch_session`] is `false`.
    #[track_caller]
    pub fn prepare_patch_session(
        &self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<PreparedPatchSession<P::Session<'_>>> {
        operation(opts, "prepare patch session", |opts| {
            admit(baseline, opts)?;
            self.binding().admit(baseline)?;
            if !self.inner().supports_patch_session() {
                return fail(
                    MetricError::new(ErrorKind::UnsupportedRequest)
                        .with_message("prepared reference does not support patch sessions"),
                );
            }
            let inner = self.inner().warm_patch_session(baseline, opts).at()?;
            opts.checkpoint()?;
            Ok(PreparedPatchSession {
                checked: CheckedPatchInner {
                    binding: self.binding().clone(),
                    inner,
                },
            })
        })
    }
}

impl<P: PreparePatchSession> PreparePatchSession for PreparedReference<P> {
    type Session<'a>
        = PreparedPatchSession<P::Session<'a>>
    where
        P: 'a;
    fn supports_patch_session(&self) -> bool {
        Self::supports_patch_session(self)
    }
    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        Self::patch_session_memory(self)
    }
    fn patch_halo_pixels(&self) -> Option<u32> {
        Self::patch_halo_pixels(self)
    }
    fn patch_alignment_pixels(&self) -> Option<u32> {
        Self::patch_alignment_pixels(self)
    }
    fn plan_patch_session(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        Self::plan_patch_session(self, query)
    }
    fn warm_patch_session<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        self.prepare_patch_session(baseline, opts)
    }
}
