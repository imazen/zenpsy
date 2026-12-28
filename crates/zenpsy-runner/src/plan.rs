use crate::api::*;
use std::num::NonZeroUsize as Nz;
use whereat::prelude::*;
use zenpixels::{AlphaMode, DiffuseWhite, PixelFormat, SampleLayout, formats};

pub(crate) fn is_hdr_color(spec: &FrameSpec) -> bool {
    match spec.layout() {
        FrameLayoutSpec::Packed(fmt) => {
            fmt.color().is_hdr() || fmt.color().diffuse_white().is_some()
        }
        FrameLayoutSpec::Planar(p) => p
            .color()
            .is_some_and(|c| c.is_hdr() || c.diffuse_white().is_some()),
        _ => false,
    }
}

pub(crate) fn is_hdr_spec(spec: &FrameSpec) -> bool {
    spec.has_hdr() || is_hdr_color(spec)
}

/// True when `src` already satisfies `target` with zero pixel conversion.
///
/// For HDR color spaces (PQ, HLG, or diffuse-white-anchored linear), auxiliary
/// `cLLI`/`mDCV` metadata presence (`has_hdr`) may differ between reference
/// and candidate without changing the pixel layout or transfer. For SDR
/// targets, `has_hdr` must still match so SDR frames carrying stray HDR
/// metadata never slip through silently.
pub(crate) fn matches_target(src: &FrameSpec, target: &FrameSpec) -> bool {
    src.layout() == target.layout()
        && src.orientation() == target.orientation()
        && (src.has_hdr() == target.has_hdr() || is_hdr_color(target))
}

fn fallback_specs(input: &FrameSpec, hdr_diffuse_white: Option<DiffuseWhite>) -> Vec<FrameSpec> {
    let FrameLayoutSpec::Packed(in_fmt) = input.layout() else {
        return Vec::new();
    };
    if input.orientation() != zenpixels::Orientation::Identity {
        return Vec::new();
    }
    let (w, h) = input.size();
    let mut out = Vec::new();
    if is_hdr_spec(input) {
        if in_fmt.layout() != SampleLayout::RGBF32
            && in_fmt.color().is_rgb()
            && matches!(in_fmt.color().alpha(), AlphaMode::None | AlphaMode::Opaque)
            && let Ok(wide_fmt) = PixelFormat::new(
                SampleLayout::RGBF32,
                in_fmt.color().clone().with_alpha(AlphaMode::None),
            )
        {
            out.push(FrameSpec::packed(w, h, wide_fmt).with_hdr(input.has_hdr()));
        }
        if hdr_diffuse_white.is_some() {
            out.push(FrameSpec::packed(w, h, formats::RGBF32_LINEAR.clone()));
        }
    } else {
        out.push(FrameSpec::packed(w, h, formats::RGBF32_LINEAR.clone()));
        out.push(FrameSpec::packed(w, h, formats::RGB8_SRGB.clone()));
    }
    out
}

/// Process budget available to this group. Units are bytes and logical CPUs.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct ResourceBudget {
    host: u64,
    device: u64,
    threads: Nz,
}

impl ResourceBudget {
    pub fn new(host_bytes: u64, device_bytes: u64, max_threads: Nz) -> Self {
        Self {
            host: host_bytes,
            device: device_bytes,
            threads: max_threads,
        }
    }

    /// Half of MemAvailable on Linux, otherwise 512 MiB. No assumed GPU.
    pub fn probe() -> Self {
        let ram = std::fs::read_to_string("/proc/meminfo").ok().and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("MemAvailable:"))?
                .split_whitespace()
                .nth(1)?
                .parse::<u64>()
                .ok()?
                .checked_mul(512)
        });
        Self::new(
            ram.unwrap_or(512 << 20),
            0,
            std::thread::available_parallelism().unwrap_or(Nz::MIN),
        )
    }
    pub fn host_bytes(self) -> u64 {
        self.host
    }
    pub fn device_bytes(self) -> u64 {
        self.device
    }
    pub fn max_threads(self) -> Nz {
        self.threads
    }
}

/// One implementation of a metric. Fallback order is caller-defined.
#[non_exhaustive]
pub enum Backend<'a> {
    Cold(Box<DynMetric<'a>>),
    Warm(Box<dyn DynPrepareReference + 'a>),
}

#[derive(Debug, Clone)]
pub struct Plan {
    pub(crate) lanes: usize,
    pub(crate) threads: Nz,
    host: u64,
    device: u64,
    pub(crate) choices: Vec<usize>,
    pub(crate) specs: Vec<FrameSpec>,
    pub(crate) preparations: Vec<Option<ResourcePlan>>,
}

impl Plan {
    pub fn lanes(&self) -> usize {
        self.lanes
    }
    pub fn threads_per_lane(&self) -> Nz {
        self.threads
    }
    pub fn host_bytes(&self) -> u64 {
        self.host
    }
    pub fn device_bytes(&self) -> u64 {
        self.device
    }
    pub fn choices(&self) -> &[usize] {
        &self.choices
    }
    /// Accepted format in registration order, one per metric.
    pub fn frame_specs(&self) -> &[FrameSpec] {
        &self.specs
    }
    pub(crate) fn query(&self, i: usize, maps: bool) -> ResourceQuery<'static> {
        let q = ResourceQuery::new(self.specs[i].clone())
            .with_candidate(self.specs[i].clone())
            .with_max_threads(self.threads)
            .with_concurrency(Nz::new(self.lanes).unwrap());
        if maps { q.with_native_map() } else { q }
    }

    // Each metric may retain scratch between calls. Sum their individual
    // envelopes. Preparation and evaluation of the same metric never overlap.
    pub(crate) fn charge(
        &mut self,
        index: usize,
        eval: ResourcePlan,
        actual: bool,
    ) -> MetricResult<()> {
        let n = self.lanes as u32;
        let (host, device, context) = if let Some(prep) = self.preparations[index].as_ref() {
            let ctx = prep.context_init().max_envelope(eval.context_init());
            if actual
                || eval.operation() == OperationKind::WarmEvaluate
                || eval.prepare_peak() == MemoryFootprint::ZERO
            {
                let dev = prep
                    .retained()
                    .device()
                    .saturating_add(
                        eval.eval_scratch()
                            .device()
                            .saturating_add(eval.output().device())
                            .saturating_mul(n.into()),
                    )
                    .max_envelope(prep.prepare_peak().device());
                (
                    ResourcePlan::combined_prepare_and_eval_host(prep, &eval, n),
                    dev,
                    ctx,
                )
            } else {
                // A fused cold plan can include preparation in its scratch.
                // Charge that peak once. Only the candidate part scales.
                let predicted = |cold: MemoryAmount, retained: MemoryAmount| match (
                    cold.upper_bound_bytes(),
                    retained.upper_bound_bytes(),
                ) {
                    (Some(one), Some(cache)) => MemoryAmount::exact(one.saturating_add(
                        one.saturating_sub(cache).saturating_mul(u64::from(n - 1)),
                    )),
                    _ => MemoryAmount::Unknown,
                };
                (
                    prep.prepare_peak().host().max_envelope(predicted(
                        eval.total_host_bytes_for_concurrency(1),
                        prep.retained().host(),
                    )),
                    prep.prepare_peak().device().max_envelope(predicted(
                        eval.total_device_bytes_for_concurrency(1),
                        prep.retained().device(),
                    )),
                    ctx,
                )
            }
        } else {
            (
                eval.total_host_bytes_for_concurrency(n),
                eval.total_device_bytes_for_concurrency(n),
                eval.context_init(),
            )
        };
        for (total, amount) in [
            (&mut self.host, host.saturating_add(context.host())),
            (&mut self.device, device.saturating_add(context.device())),
        ] {
            *total = amount
                .upper_bound_bytes()
                .and_then(|x| total.checked_add(x))
                .ok_or_else(|| resource("unknown or overflowing metric bound"))?;
        }
        Ok(())
    }

    pub(crate) fn reset(&mut self, fixed: u64, per_lane: u64) -> MetricResult<()> {
        self.device = 0;
        self.host = per_lane
            .checked_mul(self.lanes as u64)
            .and_then(|v| fixed.checked_add(v))
            .ok_or_else(|| resource("frame size overflow"))?;
        Ok(())
    }

    // Only a live reference exposes warm scratch. Keep its cache and try
    // smaller teams before selecting a different implementation.
    pub(crate) fn fit(
        &mut self,
        budget: ResourceBudget,
        reserved: (u64, u64),
        maps: bool,
        query: impl Fn(usize, ResourceQuery<'static>) -> MetricResult<ResourcePlan>,
    ) -> Result<(), (usize, At<MetricError>)> {
        let metrics = self.specs.len();
        loop {
            self.reset(reserved.0, reserved.1)
                .map_err(|e| (metrics, e))?;
            let fit = (0..metrics).try_for_each(|i| {
                query(i, self.query(i, maps))
                    .and_then(|e| self.charge(i, e, true))
                    .and_then(|()| self.check(budget))
                    .map_err(|e| (i, e))
            });
            match fit {
                Err((_, ref e)) if exhausted(e) && self.threads.get() > 1 => {
                    self.threads = Nz::new(self.threads.get() / 2).unwrap();
                }
                Err((_, ref e)) if exhausted(e) && self.lanes > 1 => {
                    self.lanes -= 1;
                    self.threads = Nz::new(budget.max_threads().get() / self.lanes).unwrap();
                }
                result => return result,
            }
        }
    }

    pub(crate) fn check(&self, budget: ResourceBudget) -> MetricResult<()> {
        if self.host > budget.host || self.device > budget.device {
            return Err(resource("memory budget exceeded"));
        }
        Ok(())
    }
}

pub(crate) fn exhausted(e: &At<MetricError>) -> bool {
    if e.error().kind() == ErrorKind::Resource {
        return true;
    }
    let mut cause = e.error().detail();
    while let Some(err) = cause {
        if err
            .downcast_ref::<std::io::Error>()
            .is_some_and(|e| e.kind() == std::io::ErrorKind::OutOfMemory)
        {
            return true;
        }
        cause = err.source();
    }
    false
}

pub(crate) fn resource(msg: &'static str) -> At<MetricError> {
    at!(MetricError::new(ErrorKind::Resource).with_message(msg))
}

#[non_exhaustive]
pub struct Runner<'a> {
    pub(crate) budget: ResourceBudget,
    pub(crate) chains: Vec<Vec<Backend<'a>>>,
    pub(crate) maps: bool,
    pub(crate) fixed: u64,
    pub(crate) per_lane: u64,
    pub(crate) hdr_diffuse_white: Option<DiffuseWhite>,
}

impl<'a> Runner<'a> {
    pub fn new(budget: ResourceBudget) -> Self {
        Self {
            budget,
            chains: Vec::new(),
            maps: false,
            fixed: 0,
            per_lane: 0,
            hdr_diffuse_white: None,
        }
    }
    pub fn with_metric(mut self, primary: Backend<'a>, alternatives: Vec<Backend<'a>>) -> Self {
        self.chains
            .push(std::iter::once(primary).chain(alternatives).collect());
        self
    }
    pub fn with_maps(mut self, enable: bool) -> Self {
        self.maps = enable;
        self
    }
    /// Explicitly anchor HDR PQ/HLG inputs to a relative-linear diffuse white
    /// (for example `DiffuseWhite::BT2408` = 203 nits) so linear-BT.709-only
    /// metrics can score HDR inputs without guessing luminance scaling.
    pub fn with_hdr_diffuse_white(mut self, white: DiffuseWhite) -> Self {
        self.hdr_diffuse_white = Some(white);
        self
    }
    /// Reserve caller-owned frames, decoder scratch, prefetch and output buffers.
    pub fn with_reservation(mut self, fixed: u64, per_lane: u64) -> Self {
        self.fixed = fixed;
        self.per_lane = per_lane;
        self
    }

    /// Plan a homogeneous group before decoding. Rechecked against warm
    /// evaluator plans after preparation and before loading any candidate.
    pub fn plan(&self, spec: &FrameSpec, count: usize) -> MetricResult<Plan> {
        self.select(spec, count, &vec![0; self.chains.len()])
    }

    pub(crate) fn select(
        &self,
        input: &FrameSpec,
        count: usize,
        start: &[usize],
    ) -> MetricResult<Plan> {
        if self.chains.is_empty() || count == 0 {
            return fail(MetricError::new(ErrorKind::InvalidConfig));
        }
        let mut choices = start.to_vec();
        loop {
            let shared = self
                .chains
                .iter()
                .zip(&choices)
                .all(|(c, i)| matches!(&c[*i], Backend::Warm(m) if m.supports_sync_prepare()));
            let max = if shared {
                count.min(self.budget.threads.get()).min(u32::MAX as usize)
            } else {
                1
            };
            let mut error = resource("no implementation fits");
            for lanes in (1..=max).rev() {
                let mut threads = self.budget.threads.get() / lanes;
                loop {
                    let mut p = Plan {
                        lanes,
                        threads: Nz::new(threads).unwrap(),
                        host: 0,
                        device: 0,
                        choices: choices.clone(),
                        specs: vec![input.clone(); choices.len()],
                        preparations: vec![None; choices.len()],
                    };
                    match self.estimate(&mut p, input) {
                        Ok(()) => return Ok(p),
                        Err(e) if exhausted(&e) => error = e,
                        Err(e) => return Err(e),
                    }
                    if threads == 1 {
                        break;
                    }
                    threads /= 2;
                }
            }
            // Lexicographic preference across ordered chains.
            let Some(i) = (0..choices.len())
                .rev()
                .find(|&i| choices[i] + 1 < self.chains[i].len())
            else {
                return Err(error);
            };
            choices[i] += 1;
            choices[i + 1..].copy_from_slice(&start[i + 1..]);
        }
    }

    pub(crate) fn reservation(&self, p: &Plan, input: &FrameSpec) -> MetricResult<(u64, u64)> {
        let mut bpp = 0u64;
        for (i, spec) in p.specs.iter().enumerate() {
            if !matches_target(input, spec)
                && !p.specs[..i].contains(spec)
                && let FrameLayoutSpec::Packed(f) = spec.layout()
            {
                bpp += f.layout().bytes_per_pixel() as u64;
            }
        }
        let bytes = input
            .pixels()
            .and_then(|px| px.checked_mul(bpp))
            .ok_or_else(|| resource("conversion overflow"))?;
        Ok((
            self.fixed.saturating_add(bytes),
            self.per_lane.saturating_add(bytes),
        ))
    }

    fn estimate(&self, p: &mut Plan, input: &FrameSpec) -> MetricResult<()> {
        // The API exposes format admission through resource queries. Prefer
        // native input; for SDR fall back to unclamped linear BT.709 then sRGB8;
        // for HDR try lossless same-color-space F32 widening, and only linearize
        // when the caller explicitly configured `hdr_diffuse_white`.
        let fallbacks = fallback_specs(input, self.hdr_diffuse_white);
        for (i, chain) in self.chains.iter().enumerate() {
            let backend = &chain[p.choices[i]];
            let mut next_fallback = fallbacks.iter();
            loop {
                let q = p.query(i, self.maps);
                let result = match backend {
                    Backend::Cold(m) => plan_score(&**m, &q),
                    Backend::Warm(m) => m
                        .plan_prepare_erased(&q.with_reference_spec(p.specs[i].clone()))
                        .and_then(|prep| {
                            p.preparations[i] = Some(prep);
                            plan_score(&**m, &q.with_delivery(OutputDelivery::Lending))
                        }),
                }
                .at_crate(crate::at_crate_info());
                match result {
                    Ok(eval) => {
                        p.charge(i, eval, false)?;
                        break;
                    }
                    Err(e) if e.error().kind() == ErrorKind::UnsupportedInput => {
                        let Some(spec) = next_fallback.next() else {
                            return Err(e);
                        };
                        p.specs[i] = spec.clone();
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        let (fixed, lane) = self.reservation(p, input)?;
        p.host = lane
            .checked_mul(p.lanes as u64)
            .and_then(|b| b.checked_add(fixed))
            .and_then(|b| b.checked_add(p.host))
            .ok_or_else(|| resource("group size overflow"))?;
        p.check(self.budget)
    }
}
