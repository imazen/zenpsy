//! Score descriptors, quality direction, and borrowed evaluation results.
use alloc::borrow::Cow;
/// Whether higher or lower values mean better visual quality.
///
/// Diagnostic features (such as mean luminance or texture complexity) can use
/// [`Direction::Unordered`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Direction {
    /// Higher indicates better quality.
    Higher,
    /// Lower indicates better quality.
    Lower,
    /// No quality ordering is defined.
    Unordered,
}
/// Mathematical linearity and compression regime of a scalar score or loss.
///
/// Encoders inspect `ScoreScale` to choose the right scalar output for each
/// optimization role:
/// - Outer multiplicative quant-field loops need degree-1 homogeneous
///   [`Self::PerceptualDistance`] or [`Self::LinearEnergy`] scales so block
///   update ratios `tile_dist / target` remain stable across quality levels.
/// - Regional Lagrangian rate-distortion search (`ΔD + λ · ΔR`) needs
///   [`Self::LinearEnergy`] so fixed `λ` does not drift as a concave
///   psychophysical curve's slope `|df/dE|` steepens near perfection or
///   flattens at heavy distortion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ScoreScale {
    /// Linearity or psychophysical compression is not declared (`0.1.0` default).
    #[default]
    Unspecified,
    /// Concave, sub-linear, or saturating human-calibrated perceptual score
    /// (such as SSIMULACRA2 `(-∞, 100]`, ColorVideoVDP JOD `[0, 10]`, or PSNR dB).
    Psychophysical,
    /// Approximately degree-1 homogeneous perceptual distance in quantization
    /// step (such as Butteraugli `d` or Margarine `d`).
    PerceptualDistance,
    /// Pre-compression additive or Minkowski distortion energy (such as
    /// `ssimulacra2.weighted_sum`, `cvvdp.distortion`, or MSE) whose regional
    /// deltas compose linearly with bit cost `λ · ΔR`.
    LinearEnergy,
}
/// How spatial [`crate::MapView`] cell magnitudes scale with image dimensions.
///
/// Spatial error maps fall into two physically distinct normalization classes:
/// - [`Self::Density`] (intensive): cell losses are `O(1)` local distortion
///   densities independent of total frame area `W × H` (`mean(map) ≈ E`).
/// - [`Self::AdditiveShare`] (extensive): cell losses are Euler attribution
///   shares whose **sum** over all active cells equals frame energy `E`
///   (`Σ_cell loss(c) ≈ E`, so `mean(map) ≈ E / (W × H)` on 1:1 maps).
///   Block-averaging an `AdditiveShare` map without multiplying by the pure
///   geometric ratio `(W × H) / A_cell` shrinks tile distortion by `W × H`
///   (`65,536×` at `256×256`, `8.3×10^6×` at 4K). Call
///   [`crate::MapView::density_loss_at`] or
///   [`crate::MapView::visit_rect_densities`] to normalize cleanly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MapNormalization {
    /// Spatial normalization is not declared (`0.1.0` default).
    #[default]
    Unspecified,
    /// Intensive per-pixel or per-cell distortion density (`O(1)` independent of `W × H`).
    Density,
    /// Extensive additive attribution share (`Σ_cell loss(c) ≈ E`).
    AdditiveShare,
    /// Diagnostic or component field (such as reference masking `M(x)`,
    /// `detail_loss`, or `artifact`) not normalized as a scalar density or share.
    DiagnosticField,
}
/// Canonical [`MapNormalization::DiagnosticField`] key for directional detail
/// or texture loss (blur, smoothing, contrast erasure).
pub const DIAGNOSTIC_DETAIL_LOSS_KEY: &str = "detail_loss";
/// Canonical [`MapNormalization::DiagnosticField`] key for directional added
/// artifact energy (ringing, blocking, overshoot, false edges).
pub const DIAGNOSTIC_ARTIFACT_KEY: &str = "artifact";
/// Canonical [`MapNormalization::DiagnosticField`] key for reference-only
/// perceptual masking or local activity adaptation fields.
pub const DIAGNOSTIC_MASKING_KEY: &str = "masking";
/// Dominant spatial pooling norm used to aggregate a spatial error map into
/// its associated scalar score.
///
/// Codecs inspecting a metric's map descriptor use `SpatialPooling` to choose
/// matching tile-level reduction without string-matching metric keys:
/// - [`Self::Mean`] / [`Self::Lp`]: use [`crate::MapView::mean_rect_density`]
///   or `L_p` pooling via [`crate::MapView::visit_rect_densities`].
/// - [`Self::Max`]: use [`crate::MapView::max_rect_density`] so localized peak
///   spikes (e.g. `butteraugli` max-norm) are not diluted across an entire
///   `16×16` macroblock or `64×64` superblock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SpatialPooling {
    /// Dominant spatial pooling norm is not declared (`0.1.0` default).
    #[default]
    Unspecified,
    /// Arithmetic mean / `L_1` pooling across spatial cells.
    Mean,
    /// Minkowski `L_p` pooling with exponent `p` (e.g. `Lp(3)`, `Lp(4)`, `Lp(16)`).
    Lp(u8),
    /// Peak / `L_∞` maximum pooling across spatial cells.
    Max,
}
/// Describes the meaning of a score or heatmap: its key, direction, unit,
/// identical-pair value, linearity regime, and spatial normalization.
///
/// `zenpsy-api` does not force metrics onto a shared 0–100 scale. Instead,
/// callers inspect `ScoreSpec` (or call [`ScoreSpec::loss`] / [`Score::loss`])
/// to interpret values consistently.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ScoreSpec {
    /// Stable identifier, unique within an assessment.
    key: Cow<'static, str>,
    /// Quality ordering.
    direction: Direction,
    /// Native unit or scale name.
    unit: Cow<'static, str>,
    /// Defined identical-pair value, if any.
    perfect: Option<f64>,
    /// Whether positive infinity is valid. NaN is never valid.
    positive_infinity: bool,
    /// Scalar linearity and psychophysical compression regime.
    scale: ScoreScale,
    /// Spatial map area-scaling normalization when used on a [`crate::MapView`].
    map_normalization: MapNormalization,
    /// Dominant spatial pooling norm aggregating cells into the scalar score.
    spatial_pooling: SpatialPooling,
}
impl ScoreSpec {
    /// Declare a scalar without an assumed identity value or range.
    pub const fn new(key: &'static str, direction: Direction) -> Self {
        Self::new_with_unit(key, direction, "")
    }
    /// Declare a scalar with a static native unit or scale in `const` / `static` contexts.
    pub const fn new_with_unit(
        key: &'static str,
        direction: Direction,
        unit: &'static str,
    ) -> Self {
        Self {
            key: Cow::Borrowed(key),
            direction,
            unit: Cow::Borrowed(unit),
            perfect: None,
            positive_infinity: false,
            scale: ScoreScale::Unspecified,
            map_normalization: MapNormalization::Unspecified,
            spatial_pooling: SpatialPooling::Unspecified,
        }
    }
    /// Replace the stable identifier, including a name computed at runtime.
    pub fn with_key(mut self, key: impl Into<Cow<'static, str>>) -> Self {
        self.key = key.into();
        self
    }
    /// Stable output identifier.
    pub fn key(&self) -> &str {
        &self.key
    }
    /// Native quality ordering.
    pub const fn direction(&self) -> Direction {
        self.direction
    }
    /// Native unit or scale name.
    pub fn unit(&self) -> &str {
        &self.unit
    }
    /// Defined identical-pair value, if any.
    pub const fn perfect(&self) -> Option<f64> {
        self.perfect
    }
    /// Whether positive infinity is accepted as a scalar value.
    pub const fn positive_infinity(&self) -> bool {
        self.positive_infinity
    }
    /// Linearity and psychophysical compression regime of this scalar.
    pub const fn scale(&self) -> ScoreScale {
        self.scale
    }
    /// Spatial map scaling normalization when this descriptor labels a [`crate::MapView`].
    pub const fn map_normalization(&self) -> MapNormalization {
        self.map_normalization
    }
    /// Dominant spatial pooling norm used to aggregate this map into a scalar.
    pub const fn spatial_pooling(&self) -> SpatialPooling {
        self.spatial_pooling
    }
    /// Declare the linearity regime of this scalar in `const` / `static` contexts.
    pub const fn with_scale(mut self, scale: ScoreScale) -> Self {
        self.scale = scale;
        self
    }
    /// Declare whether spatial map cells are intensive densities or extensive
    /// additive shares in `const` / `static` contexts.
    pub const fn with_map_normalization(mut self, normalization: MapNormalization) -> Self {
        self.map_normalization = normalization;
        self
    }
    /// Declare the dominant spatial pooling norm in `const` / `static` contexts.
    pub const fn with_spatial_pooling(mut self, pooling: SpatialPooling) -> Self {
        self.spatial_pooling = pooling;
        self
    }
    /// Configure infinity independently of any identical-pair value.
    pub const fn with_positive_infinity(mut self, allowed: bool) -> Self {
        self.positive_infinity = allowed;
        self
    }
    /// Name the native unit or scale.
    pub fn with_unit(mut self, unit: impl Into<Cow<'static, str>>) -> Self {
        self.unit = unit.into();
        self
    }
    /// Set the identical-pair value, permitting positive infinity if specified.
    ///
    /// # Panics
    /// Panics for NaN or negative infinity, which cannot be valid scores.
    pub const fn with_perfect(mut self, value: f64) -> Self {
        assert!(
            !value.is_nan() && value != f64::NEG_INFINITY,
            "invalid identical-pair value"
        );
        self.perfect = Some(value);
        self.positive_infinity = value == f64::INFINITY;
        self
    }
    /// Convert a native score into a non-negative, lower-is-better distance
    /// from [`Self::perfect`] (`0.0` = matches the perfect score).
    ///
    /// Computes `(value - perfect).max(0.0)` for [`Direction::Lower`] and
    /// `(perfect - value).max(0.0)` for [`Direction::Higher`]. Not bounded to
    /// `[0, 1]` and not comparable across different metrics.
    ///
    /// Returns `None` for [`Direction::Unordered`], metrics without a finite
    /// [`Self::perfect`] value (such as PSNR where identical is `∞`), or
    /// non-finite values.
    pub fn loss(&self, value: f64) -> Option<f64> {
        if !value.is_finite() {
            return None;
        }
        let perfect = self.perfect?;
        if !perfect.is_finite() {
            return None;
        }
        let raw = match self.direction {
            Direction::Lower => value - perfect,
            Direction::Higher => perfect - value,
            Direction::Unordered => return None,
        };
        if !raw.is_finite() {
            return None;
        }
        Some(raw.max(0.0))
    }
}
/// One scalar score paired with its [`ScoreSpec`] descriptor.
///
/// Read `score.value` for the metric's native number, or call [`Score::loss`]
/// to convert it into a `0.0`-is-identical, lower-is-better distortion value.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Score<'a> {
    /// Scalar meaning.
    pub spec: &'a ScoreSpec,
    /// Native value.
    pub value: f64,
}
impl<'a> Score<'a> {
    /// Borrow a descriptor for a native value.
    pub const fn new(spec: &'a ScoreSpec, value: f64) -> Self {
        Self { spec, value }
    }
    /// Convert this score into a non-negative, lower-is-better distance from
    /// its perfect value (see [`ScoreSpec::loss`] for the exact formula and
    /// `None` cases).
    pub fn loss(&self) -> Option<f64> {
        self.spec.loss(self.value)
    }
}
/// Whether a [`ScoreSpec`] defines a finite ordered distance from `perfect`
/// (determined strictly from the descriptor so selection never flips across
/// candidates when a value is `+inf`).
const fn has_finite_loss_spec(spec: &ScoreSpec) -> bool {
    !matches!(spec.direction(), Direction::Unordered)
        && match spec.perfect() {
            Some(p) => p.is_finite(),
            None => false,
        }
}

/// Result of a quality metric evaluation: one or more named scalar scores plus
/// optional spatial error maps (heatmaps).
///
/// **Callers** normally read [`Self::primary_score`], [`Self::score`], and
/// [`Self::primary_map`] / [`Self::map`]. Concrete metric outputs may also
/// expose extra metric-specific methods directly.
///
/// **Implementers** must emit at least one uniquely named score in stable
/// order, with the headline score first.
pub trait Evaluation {
    /// All scalar outputs and their semantics, headline first when applicable.
    fn scores(&self) -> impl Iterator<Item = Score<'_>>;
    /// Visit scores without allocating an erased iterator. Implementations
    /// overriding this method must expose exactly the same order and values.
    fn visit_scores<'a>(&'a self, visitor: &mut dyn FnMut(Score<'a>)) {
        self.scores().for_each(visitor);
    }
    /// Visit maps without allocating an erased iterator, with the same views
    /// and order as [`Self::maps`].
    fn visit_maps<'a>(&'a self, visitor: &mut dyn FnMut(crate::MapView<'a>)) {
        self.maps().for_each(visitor);
    }
    /// Borrow native map planes when diagnostics were requested. The default
    /// publishes none; a metric without diagnostics must refuse a request.
    /// Native fields remain accessible even when no common map view is exposed.
    fn maps(&self) -> impl Iterator<Item = crate::MapView<'_>> {
        core::iter::empty()
    }
    /// Look up a named scalar in native output order.
    fn score<'a>(&'a self, key: &str) -> Option<Score<'a>> {
        let mut out = None;
        self.visit_scores(&mut |s| {
            if out.is_none() && s.spec.key() == key {
                out = Some(s);
            }
        });
        out
    }
    /// First scalar in native output order.
    fn primary_score<'a>(&'a self) -> Option<Score<'a>> {
        let mut out = None;
        self.visit_scores(&mut |s| {
            if out.is_none() {
                out = Some(s);
            }
        });
        out
    }
    /// First scalar marked [`ScoreScale::LinearEnergy`] with a finite loss, if any.
    ///
    /// Regional rate-distortion loops prefer this over a concave
    /// [`ScoreScale::Psychophysical`] headline score so Lagrangian deltas
    /// `ΔE + λ · ΔR` remain locally linear across quality tiers.
    fn linear_energy_score<'a>(&'a self) -> Option<Score<'a>> {
        let mut out = None;
        self.visit_scores(&mut |s| {
            if out.is_none() && s.spec.scale() == ScoreScale::LinearEnergy && s.loss().is_some() {
                out = Some(s);
            }
        });
        out
    }
    /// Pick a score suited to comparing small local edits (rate-distortion
    /// optimization, or RDO) in a single zero-allocation pass.
    ///
    /// A maximum-based score ([`SpatialPooling::Max`]) often does not change
    /// when you edit a block that is not the worst pixel in the frame, so this
    /// prefers scores that respond to local edits. Selection depends strictly
    /// on each [`ScoreSpec`] descriptor (never on runtime values, so the
    /// chosen score key stays fixed across candidates):
    ///
    /// 1. First [`ScoreScale::LinearEnergy`] score whose
    ///    [`ScoreSpec::spatial_pooling`] is not [`SpatialPooling::Max`] and
    ///    whose descriptor defines an ordered finite [`ScoreSpec::perfect`],
    /// 2. Else first score whose [`ScoreSpec::spatial_pooling`] is not
    ///    [`SpatialPooling::Max`] and whose descriptor defines an ordered
    ///    finite [`ScoreSpec::perfect`],
    /// 3. Else [`Self::primary_score`].
    ///
    /// Compare candidates with [`Score::loss`], which may still be `None` (for
    /// example PSNR where `perfect` is `∞`). Check `score.spec.scale()` before
    /// assuming the loss is linear for a fixed Lagrangian multiplier `λ`.
    /// Metric implementers emitting multiple `LinearEnergy` outputs should
    /// list the whole-image energy before single-component energies.
    fn rdo_score<'a>(&'a self) -> Option<Score<'a>> {
        let mut best_linear = None;
        let mut best_non_max = None;
        let mut first = None;
        self.visit_scores(&mut |s| {
            if first.is_none() {
                first = Some(s);
            }
            if s.spec.spatial_pooling() != SpatialPooling::Max && has_finite_loss_spec(s.spec) {
                if best_linear.is_none() && s.spec.scale() == ScoreScale::LinearEnergy {
                    best_linear = Some(s);
                }
                if best_non_max.is_none() {
                    best_non_max = Some(s);
                }
            }
        });
        best_linear.or(best_non_max).or(first)
    }
    /// Find a native map by exact key without allocating.
    fn map<'a>(&'a self, key: &str) -> Option<crate::MapView<'a>> {
        let mut out = None;
        self.visit_maps(&mut |m| {
            if out.is_none() && m.spec.key() == key {
                out = Some(m);
            }
        });
        out
    }
    /// First native map, without resampling or allocating.
    fn primary_map<'a>(&'a self) -> Option<crate::MapView<'a>> {
        let mut out = None;
        self.visit_maps(&mut |m| {
            if out.is_none() {
                out = Some(m);
            }
        });
        out
    }
    /// Pick a spatial error map suited to closed-loop RDO steering in a single
    /// zero-allocation pass.
    ///
    /// Selection depends strictly on [`ScoreSpec`] descriptors (never runtime
    /// values), skipping diagnostic fields ([`MapNormalization::DiagnosticField`])
    /// and concave [`ScoreScale::Psychophysical`] maps:
    ///
    /// 1. First ordered finite-loss map declaring [`ScoreScale::LinearEnergy`]
    ///    or [`ScoreScale::PerceptualDistance`],
    /// 2. Else first ordered finite-loss map with [`ScoreScale::Unspecified`],
    /// 3. Else `None`.
    fn rdo_map<'a>(&'a self) -> Option<crate::MapView<'a>> {
        let mut best_explicit = None;
        let mut best_unspecified = None;
        self.visit_maps(&mut |m| {
            if m.spec.map_normalization() == MapNormalization::DiagnosticField
                || !has_finite_loss_spec(m.spec)
            {
                return;
            }
            match m.spec.scale() {
                ScoreScale::LinearEnergy | ScoreScale::PerceptualDistance => {
                    if best_explicit.is_none() {
                        best_explicit = Some(m);
                    }
                }
                ScoreScale::Unspecified => {
                    if best_unspecified.is_none() {
                        best_unspecified = Some(m);
                    }
                }
                ScoreScale::Psychophysical => {}
            }
        });
        best_explicit.or(best_unspecified)
    }
}

/// Short-lived borrowed view of an [`Evaluation`], passed to callbacks in
/// lending methods like [`crate::PreparedReference::with_evaluation`] and
/// [`crate::PatchSession::try_patch`].
///
/// Cannot outlive the callback, letting metrics reuse internal buffers without
/// cloning heatmaps on every candidate.
#[derive(Clone, Copy)]
pub struct EvaluationRef<'a> {
    inner: &'a dyn EvaluationAccess,
}
impl<'a> EvaluationRef<'a> {
    /// Borrow a concrete assessment without boxing or copying its maps.
    pub fn new<T: Evaluation>(value: &'a T) -> Self {
        Self { inner: value }
    }
    /// Visit every named scalar in native output order.
    pub fn visit_scores(self, mut visitor: impl FnMut(Score<'a>)) {
        self.inner.visit_scores(&mut visitor);
    }
    /// Visit every native map in output order.
    pub fn visit_maps(self, mut visitor: impl FnMut(crate::MapView<'a>)) {
        self.inner.visit_maps(&mut visitor);
    }
    /// Look up a named scalar without allocating.
    pub fn score(self, key: &str) -> Option<Score<'a>> {
        let mut found = None;
        self.visit_scores(|s| {
            if found.is_none() && s.spec.key() == key {
                found = Some(s);
            }
        });
        found
    }
    /// Return the first (headline) scalar without allocating.
    pub fn primary_score(self) -> Option<Score<'a>> {
        let mut found = None;
        self.visit_scores(|s| {
            if found.is_none() {
                found = Some(s);
            }
        });
        found
    }
    /// Return the first scalar marked [`ScoreScale::LinearEnergy`] with a finite
    /// loss without allocating, if any.
    pub fn linear_energy_score(self) -> Option<Score<'a>> {
        let mut found = None;
        self.visit_scores(|s| {
            if found.is_none() && s.spec.scale() == ScoreScale::LinearEnergy && s.loss().is_some() {
                found = Some(s);
            }
        });
        found
    }
    /// Pick a score suited to comparing small local edits without allocating
    /// (see [`Evaluation::rdo_score`] for the descriptor-based selection order).
    pub fn rdo_score(self) -> Option<Score<'a>> {
        let mut best_linear = None;
        let mut best_non_max = None;
        let mut first = None;
        self.visit_scores(|s| {
            if first.is_none() {
                first = Some(s);
            }
            if s.spec.spatial_pooling() != SpatialPooling::Max && has_finite_loss_spec(s.spec) {
                if best_linear.is_none() && s.spec.scale() == ScoreScale::LinearEnergy {
                    best_linear = Some(s);
                }
                if best_non_max.is_none() {
                    best_non_max = Some(s);
                }
            }
        });
        best_linear.or(best_non_max).or(first)
    }
    /// Look up a named native map without allocating.
    pub fn map(self, key: &str) -> Option<crate::MapView<'a>> {
        let mut found = None;
        self.visit_maps(|m| {
            if found.is_none() && m.spec.key() == key {
                found = Some(m);
            }
        });
        found
    }
    /// Return the first native map without allocating, if any.
    pub fn primary_map(self) -> Option<crate::MapView<'a>> {
        let mut found = None;
        self.visit_maps(|m| {
            if found.is_none() {
                found = Some(m);
            }
        });
        found
    }
    /// Pick a spatial error map suited to closed-loop RDO steering without
    /// allocating (see [`Evaluation::rdo_map`] for descriptor selection order).
    pub fn rdo_map(self) -> Option<crate::MapView<'a>> {
        let mut best_explicit = None;
        let mut best_unspecified = None;
        self.visit_maps(|m| {
            if m.spec.map_normalization() == MapNormalization::DiagnosticField
                || !has_finite_loss_spec(m.spec)
            {
                return;
            }
            match m.spec.scale() {
                ScoreScale::LinearEnergy | ScoreScale::PerceptualDistance => {
                    if best_explicit.is_none() {
                        best_explicit = Some(m);
                    }
                }
                ScoreScale::Unspecified => {
                    if best_unspecified.is_none() {
                        best_unspecified = Some(m);
                    }
                }
                ScoreScale::Psychophysical => {}
            }
        });
        best_explicit.or(best_unspecified)
    }
}
pub(crate) trait EvaluationAccess {
    fn visit_scores<'a>(&'a self, visitor: &mut dyn FnMut(Score<'a>));
    fn visit_maps<'a>(&'a self, visitor: &mut dyn FnMut(crate::MapView<'a>));
}
impl<T: Evaluation> EvaluationAccess for T {
    fn visit_scores<'a>(&'a self, visitor: &mut dyn FnMut(Score<'a>)) {
        Evaluation::visit_scores(self, visitor);
    }
    fn visit_maps<'a>(&'a self, visitor: &mut dyn FnMut(crate::MapView<'a>)) {
        Evaluation::visit_maps(self, visitor);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErasedEvaluation;

    struct VecEval(alloc::vec::Vec<(ScoreSpec, f64)>);
    impl Evaluation for VecEval {
        fn scores(&self) -> impl Iterator<Item = Score<'_>> {
            self.0.iter().map(|(spec, v)| Score::new(spec, *v))
        }
    }

    #[test]
    fn rdo_score_prefers_non_max_linear_energy_then_non_max_then_primary() {
        // 1. Headline Psychophysical + LinearEnergy -> picks LinearEnergy.
        let ssim2 = VecEval(alloc::vec![
            (
                ScoreSpec::new("ssimulacra2", Direction::Higher)
                    .with_perfect(100.0)
                    .with_scale(ScoreScale::Psychophysical),
                82.0,
            ),
            (
                ScoreSpec::new("ssimulacra2.weighted_sum", Direction::Lower)
                    .with_perfect(0.0)
                    .with_scale(ScoreScale::LinearEnergy)
                    .with_spatial_pooling(SpatialPooling::Mean),
                0.15,
            ),
        ]);
        assert_eq!(
            ssim2.rdo_score().unwrap().spec.key(),
            "ssimulacra2.weighted_sum"
        );
        assert_eq!(
            EvaluationRef::new(&ssim2).rdo_score().unwrap().spec.key(),
            "ssimulacra2.weighted_sum"
        );

        // 2. Max-pooled LinearEnergy is skipped in favor of non-Max LinearEnergy.
        let max_energy = VecEval(alloc::vec![
            (
                ScoreSpec::new("e_max", Direction::Lower)
                    .with_perfect(0.0)
                    .with_scale(ScoreScale::LinearEnergy)
                    .with_spatial_pooling(SpatialPooling::Max),
                2.0,
            ),
            (
                ScoreSpec::new("e_mean", Direction::Lower)
                    .with_perfect(0.0)
                    .with_scale(ScoreScale::LinearEnergy)
                    .with_spatial_pooling(SpatialPooling::Mean),
                0.5,
            ),
        ]);
        assert_eq!(max_energy.rdo_score().unwrap().spec.key(), "e_mean");

        // 3. Margarine/Butteraugli layout: Max first, followed by p1/p3 -> skips Max, picks first non-Max.
        let marg = VecEval(alloc::vec![
            (
                ScoreSpec::new("max", Direction::Lower)
                    .with_perfect(0.0)
                    .with_scale(ScoreScale::PerceptualDistance)
                    .with_spatial_pooling(SpatialPooling::Max),
                3.5,
            ),
            (
                ScoreSpec::new("p1", Direction::Lower)
                    .with_perfect(0.0)
                    .with_scale(ScoreScale::PerceptualDistance)
                    .with_spatial_pooling(SpatialPooling::Mean),
                0.4,
            ),
            (
                ScoreSpec::new("p3", Direction::Lower)
                    .with_perfect(0.0)
                    .with_scale(ScoreScale::PerceptualDistance)
                    .with_spatial_pooling(SpatialPooling::Lp(3)),
                0.9,
            ),
        ]);
        assert_eq!(marg.rdo_score().unwrap().spec.key(), "p1");
        assert_eq!(
            EvaluationRef::new(&marg).rdo_score().unwrap().spec.key(),
            "p1"
        );

        // 4. Max primary + non-loss scores (Unordered, +inf perfect) -> falls back to primary.
        let fallback = VecEval(alloc::vec![
            (
                ScoreSpec::new("only_max", Direction::Lower)
                    .with_perfect(0.0)
                    .with_spatial_pooling(SpatialPooling::Max),
                1.2,
            ),
            (ScoreSpec::new("diag", Direction::Unordered), 0.5),
            (
                ScoreSpec::new("psnr", Direction::Higher).with_perfect(f64::INFINITY),
                40.0,
            ),
        ]);
        assert_eq!(fallback.rdo_score().unwrap().spec.key(), "only_max");

        // 5. Descriptor-only selection stays invariant even if a score value is +inf.
        let inf_first = VecEval(alloc::vec![
            (
                ScoreSpec::new("e1", Direction::Lower)
                    .with_perfect(0.0)
                    .with_positive_infinity(true)
                    .with_scale(ScoreScale::LinearEnergy),
                f64::INFINITY,
            ),
            (
                ScoreSpec::new("e2", Direction::Lower)
                    .with_perfect(0.0)
                    .with_scale(ScoreScale::LinearEnergy),
                1.0,
            ),
        ]);
        assert_eq!(inf_first.rdo_score().unwrap().spec.key(), "e1");

        // 6. Empty evaluation -> None.
        let empty = VecEval(alloc::vec![]);
        assert!(empty.rdo_score().is_none());
        assert!(EvaluationRef::new(&empty).rdo_score().is_none());

        // 7. Zero-allocation guarantee on both concrete and erased evaluations.
        let info = allocation_counter::measure(|| {
            assert_eq!(marg.rdo_score().unwrap().spec.key(), "p1");
            assert_eq!(
                EvaluationRef::new(&marg).rdo_score().unwrap().spec.key(),
                "p1"
            );
        });
        assert_eq!(info.count_total, 0);

        let erased = ErasedEvaluation::new(marg);
        let info = allocation_counter::measure(|| {
            assert_eq!(erased.rdo_score().unwrap().spec.key(), "p1");
            assert_eq!(
                EvaluationRef::new(&erased).rdo_score().unwrap().spec.key(),
                "p1"
            );
        });
        assert_eq!(info.count_total, 0);
    }

    #[test]
    fn rdo_map_prefers_explicit_non_diagnostic_and_skips_psychophysical_zero_alloc() {
        struct MapEval {
            maps: alloc::vec::Vec<(ScoreSpec, alloc::vec::Vec<f32>)>,
        }
        impl Evaluation for MapEval {
            fn scores(&self) -> impl Iterator<Item = Score<'_>> {
                core::iter::empty()
            }
            fn maps(&self) -> impl Iterator<Item = crate::MapView<'_>> {
                self.maps
                    .iter()
                    .map(|(spec, vals)| crate::MapView::from_f32(spec, vals, 4, 4).unwrap())
            }
        }

        let eval = MapEval {
            maps: alloc::vec![
                (
                    ScoreSpec::new("masking", Direction::Unordered)
                        .with_map_normalization(MapNormalization::DiagnosticField),
                    alloc::vec![1.0; 16],
                ),
                (
                    ScoreSpec::new("ssim_map", Direction::Higher)
                        .with_perfect(100.0)
                        .with_scale(ScoreScale::Psychophysical)
                        .with_map_normalization(MapNormalization::Density),
                    alloc::vec![95.0; 16],
                ),
                (
                    ScoreSpec::new("legacy.diffmap", Direction::Lower)
                        .with_perfect(0.0)
                        .with_map_normalization(MapNormalization::Density),
                    alloc::vec![0.5; 16],
                ),
                (
                    ScoreSpec::new("rdo.diffmap", Direction::Lower)
                        .with_perfect(0.0)
                        .with_scale(ScoreScale::PerceptualDistance)
                        .with_map_normalization(MapNormalization::Density),
                    alloc::vec![0.25; 16],
                ),
            ],
        };
        let info = allocation_counter::measure(|| {
            assert_eq!(eval.rdo_map().unwrap().spec.key(), "rdo.diffmap");
            assert_eq!(
                EvaluationRef::new(&eval).rdo_map().unwrap().spec.key(),
                "rdo.diffmap"
            );
        });
        assert_eq!(info.count_total, 0);

        let erased = ErasedEvaluation::new(eval);
        let info = allocation_counter::measure(|| {
            assert_eq!(erased.rdo_map().unwrap().spec.key(), "rdo.diffmap");
            assert_eq!(
                EvaluationRef::new(&erased).rdo_map().unwrap().spec.key(),
                "rdo.diffmap"
            );
        });
        assert_eq!(info.count_total, 0);

        let diag_only = MapEval {
            maps: alloc::vec![
                (
                    ScoreSpec::new("detail_loss", Direction::Lower)
                        .with_perfect(0.0)
                        .with_scale(ScoreScale::LinearEnergy)
                        .with_map_normalization(MapNormalization::DiagnosticField),
                    alloc::vec![0.1; 16],
                ),
                (
                    ScoreSpec::new("psy_only", Direction::Higher)
                        .with_perfect(100.0)
                        .with_scale(ScoreScale::Psychophysical),
                    alloc::vec![99.0; 16],
                ),
            ],
        };
        assert!(diag_only.rdo_map().is_none());
        assert!(EvaluationRef::new(&diag_only).rdo_map().is_none());
    }

    #[test]
    fn map_view_energy_parity_and_fail_closed_psychophysical() {
        let amp = alloc::vec![
            0.5f32, 1.5, 2.0, 3.0, 1.0, 0.25, 4.0, 0.75, 0.5, 1.5, 2.0, 3.0, 1.0, 0.25, 4.0, 0.75
        ];
        let energy: alloc::vec::Vec<f32> = amp.iter().map(|&a| a * a).collect();

        let pd_spec = ScoreSpec::new("pd", Direction::Lower)
            .with_perfect(0.0)
            .with_scale(ScoreScale::PerceptualDistance)
            .with_map_normalization(MapNormalization::Density);
        let en_spec = ScoreSpec::new("en", Direction::Lower)
            .with_perfect(0.0)
            .with_scale(ScoreScale::LinearEnergy)
            .with_map_normalization(MapNormalization::Density);
        let psy_spec = ScoreSpec::new("psy", Direction::Higher)
            .with_perfect(100.0)
            .with_scale(ScoreScale::Psychophysical);

        let pd_map = crate::MapView::from_f32(&pd_spec, &amp, 4, 4).unwrap();
        let en_map = crate::MapView::from_f32(&en_spec, &energy, 4, 4).unwrap();
        let psy_map = crate::MapView::from_f32(&psy_spec, &amp, 4, 4).unwrap();

        let rect = zenpixels::PixelRect::new(0, 0, 4, 4);
        let e_pd = pd_map.mean_rect_energy(rect).unwrap();
        let e_en = en_map.mean_rect_energy(rect).unwrap();
        assert!((e_pd - e_en).abs() < 1e-6, "pd={e_pd} vs en={e_en}");

        let err = psy_map.mean_rect_energy(rect).unwrap_err();
        assert_eq!(err.error().kind(), crate::ErrorKind::UnsupportedRequest);
    }
}
