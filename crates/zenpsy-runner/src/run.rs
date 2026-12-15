use crate::{
    Backend, Plan, Runner,
    api::*,
    plan::{exhausted, resource},
};
use how_far::{Pulse, StopOnly};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use whereat::prelude::*;
use zenpixels::PixelBuf;
use zenpixels_convert::{ConvertError, ConvertPolicy, PeakSource, PixelPlan};

/// Lazy loaders can return either borrowed views or owned frames.
pub trait Frame {
    fn view(&self) -> FrameView<'_>;
}
impl Frame for PixelBuf {
    fn view(&self) -> FrameView<'_> {
        self.as_view().into()
    }
}
impl Frame for FrameView<'_> {
    fn view(&self) -> FrameView<'_> {
        self.clone()
    }
}

fn convert(
    src: &FrameView<'_>,
    target: &FrameSpec,
    pulse: &dyn Pulse,
) -> MetricResult<Option<PixelBuf>> {
    if src.size() != target.size() {
        return fail(MetricError::new(ErrorKind::DimensionMismatch));
    }
    let spec = FrameSpec::from_frame(src);
    if spec.layout() == target.layout() {
        return Ok(None);
    }
    let (FrameView::Packed(v), FrameLayoutSpec::Packed(fmt)) = (src, target.layout()) else {
        return fail(MetricError::new(ErrorKind::UnsupportedInput));
    };
    if spec.orientation() != zenpixels::Orientation::Identity || spec.has_hdr() {
        return fail(MetricError::new(ErrorKind::UnsupportedInput));
    }
    PixelPlan::convert_with_pulse(
        v,
        fmt,
        &ConvertPolicy::canvas_render(),
        PeakSource::Measured,
        Some(pulse),
    )
    .map(Some)
    .map_err(|e| {
        let kind = match e.error() {
            ConvertError::Cancelled(r) => ErrorKind::Stopped(*r),
            ConvertError::AllocationFailed => ErrorKind::Resource,
            _ => ErrorKind::UnsupportedInput,
        };
        MetricError::from_located(kind, e)
    })
}

/// Keep the native view and at most one buffer for each admitted conversion.
/// Derive bytes from the composited linear frame when both are requested.
struct Fanout<'a> {
    raw: FrameView<'a>,
    converted: Vec<PixelBuf>,
}
impl<'a> Fanout<'a> {
    fn new(raw: FrameView<'a>, targets: &[FrameSpec], pulse: &dyn Pulse) -> MetricResult<Self> {
        let mut converted = Vec::<PixelBuf>::new();
        let spec = FrameSpec::from_frame(&raw);
        if targets[0].size() != raw.size() {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        for linear in [true, false] {
            for target in targets {
                if spec.layout() == target.layout() {
                    continue;
                }
                let FrameLayoutSpec::Packed(fmt) = target.layout() else {
                    return fail(MetricError::new(ErrorKind::UnsupportedInput));
                };
                if (fmt == &zenpixels::formats::RGBF32_LINEAR) != linear
                    || converted.iter().any(|b| b.format() == fmt)
                {
                    continue;
                }
                let src = converted
                    .first()
                    .map(Frame::view)
                    .unwrap_or_else(|| raw.clone());
                if let Some(buf) = convert(&src, target, pulse)? {
                    converted.push(buf)
                }
            }
        }
        Ok(Self { raw, converted })
    }
    fn get(&self, target: &FrameSpec) -> FrameView<'_> {
        self.converted
            .iter()
            .find(|b| matches!(target.layout(),FrameLayoutSpec::Packed(f) if f==b.format()))
            .map(Frame::view)
            .unwrap_or_else(|| self.raw.clone())
    }
}

type Evaluate<'a> = dyn FnMut(
        usize,
        &FrameView<'_>,
        &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()>
    + 'a;
type Failure = (usize, At<MetricError>);
type Sink<'a> = dyn Fn(usize, usize, &EvaluationRef<'_>) -> MetricResult<()> + Sync + 'a;
enum Local<'a> {
    Cold(&'a mut DynMetric<'a>),
    Warm(Box<dyn DynWarmReference>),
}

impl Runner<'_> {
    /// Score one group. `load` is called on demand, once per candidate in
    /// normal operation. `emit(candidate, metric, result)` borrows all maps.
    /// Concurrent callbacks may arrive out of order. Progress counts candidates.
    pub fn run<I: Frame>(
        &mut self,
        reference: &FrameView<'_>,
        count: usize,
        load: impl Fn(usize) -> MetricResult<I> + Sync,
        pulse: &dyn Pulse,
        emit: &Sink<'_>,
    ) -> MetricResult<Plan> {
        let spec = FrameSpec::from_frame(reference);
        let mut start = vec![0; self.chains.len()];
        let stop = StopOnly::borrowed(pulse);
        EvalOpts::new().with_pulse(&stop).checkpoint()?;
        let mut done = Vec::new();
        done.try_reserve_exact(count)
            .map_err(|_| resource("candidate progress"))?;
        done.resize_with(count, || AtomicUsize::new(0));
        loop {
            EvalOpts::new().with_pulse(&stop).checkpoint()?;
            let mut plan = self.select(&spec, count, &start)?;
            let targets = plan.specs.clone();
            let refs = Fanout::new(reference.clone(), &targets, &stop)?;
            let mut opts = EvalOpts::new()
                .with_pulse(&stop)
                .with_max_threads(plan.threads);
            if self.maps {
                opts = opts.with_native_map()
            }
            let metrics = self.chains.len();

            let visit = |index: usize,
                         opts: EvalOpts<'_>,
                         eval: &mut Evaluate<'_>|
             -> Result<(), Failure> {
                let first = done[index].load(Relaxed);
                if first == metrics {
                    return Ok(());
                }
                opts.checkpoint().map_err(|e| (metrics, e))?;
                let input = load(index).map_err(|e| (metrics, e))?;
                let frames =
                    Fanout::new(input.view(), &targets, &stop).map_err(|e| (metrics, e))?;
                for (i, target) in targets.iter().enumerate().skip(first) {
                    let candidate = frames.get(target);
                    opts.checkpoint().map_err(|e| (metrics, e))?;
                    let mut delivered = false;
                    eval(i, &candidate, &mut |out| {
                        delivered = true;
                        emit(index, i, out)
                    })
                    .map_err(|e| (if delivered { metrics } else { i }, e))?;
                    done[index].store(i + 1, Relaxed);
                }
                pulse.advance(1);
                Ok(())
            };
            let (fixed, lane) = self.reservation(&plan, &spec)?;
            let result = (|| -> Result<(), Failure> {
                let mut local = Vec::new();
                let mut shared = Vec::new();
                for (i, chain) in self.chains.iter_mut().enumerate() {
                    opts.checkpoint().map_err(|e| (metrics, e))?;
                    let r = refs.get(&targets[i]);
                    let backend = &mut chain[plan.choices[i]];
                    match backend {
                        Backend::Cold(m) => local.push(Local::Cold(&mut **m)),
                        Backend::Warm(m) if plan.lanes > 1 => {
                            shared.push(
                                m.warm_reference_erased_sync(&r, opts)
                                    .ok_or_else(|| {
                                        (i, at!(MetricError::new(ErrorKind::UnsupportedRequest)))
                                    })?
                                    .map_err(|e| (i, e))?,
                            );
                        }
                        Backend::Warm(m) => local.push(Local::Warm(
                            m.warm_reference_erased(&r, opts).map_err(|e| (i, e))?,
                        )),
                    }
                }
                plan.fit(self.budget, (fixed, lane), self.maps, |i, q| {
                    if shared.is_empty() {
                        match &local[i] {
                            Local::Cold(m) => plan_score(&**m, &q),
                            Local::Warm(w) => {
                                w.plan_eval(&q.with_delivery(OutputDelivery::Lending))
                            }
                        }
                    } else {
                        shared[i].plan_eval(&q.with_delivery(OutputDelivery::Lending))
                    }
                })?;
                let opts = opts.with_max_threads(plan.threads);
                if shared.is_empty() {
                    for index in 0..count {
                        visit(index, opts, &mut |i, c, sink| match &mut local[i] {
                            Local::Warm(w) => w.with_evaluation(c, opts, sink),
                            Local::Cold(m) => sink(&EvaluationRef::new(&score(
                                *m,
                                &refs.get(&targets[i]),
                                c,
                                opts,
                            )?)),
                        })?;
                    }
                    return Ok(());
                }
                let next = AtomicUsize::new(0);
                let worker = || -> Result<(), Failure> {
                    loop {
                        let index = next.fetch_add(1, Relaxed);
                        if index >= count {
                            return Ok(());
                        }
                        if let Err(e) = visit(index, opts, &mut |i, c, sink| {
                            shared[i].as_ref().with_evaluation_shared(c, opts, sink)
                        }) {
                            next.store(count, Relaxed);
                            return Err(e);
                        }
                    }
                };
                let parallel = std::thread::scope(|s| {
                    let workers: Vec<_> = (1..plan.lanes).map(|_| s.spawn(worker)).collect();
                    let mut result = worker();
                    for w in workers {
                        result = result.and(w.join().expect("metric worker panicked"))
                    }
                    result
                });
                // Send + Sync permits sharing a cache but does not require
                // a native shared evaluator. Reuse the same cache serially.
                if matches!(&parallel,Err((i,e)) if *i<metrics && e.error().kind()==ErrorKind::UnsupportedRequest)
                {
                    plan.lanes = 1;
                    plan.fit(self.budget, (fixed, lane), self.maps, |i, q| {
                        shared[i].plan_eval(&q.with_delivery(OutputDelivery::Lending))
                    })?;
                    for index in 0..count {
                        let opts = opts.with_max_threads(plan.threads);
                        visit(index, opts, &mut |i, c, sink| {
                            shared[i].as_mut().with_evaluation(c, opts, sink)
                        })?;
                    }
                    return Ok(());
                }
                parallel
            })();
            match result {
                Ok(()) => return Ok(plan),
                Err((i, e))
                    if i < metrics
                        && exhausted(&e)
                        && plan.choices[i] + 1 < self.chains[i].len() =>
                {
                    start[i] = plan.choices[i] + 1;
                }
                Err((_, e)) => return Err(e),
            }
        }
    }
}
