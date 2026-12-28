use how_far::{NoPulse, Stop, StopOnly, StopReason};
use std::{
    num::NonZeroUsize as Nz,
    sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicUsize, Ordering::SeqCst},
    },
};
use zenpixels::{PixelBuf, PixelFormat};
use zenpsy_runner::{Backend, Frame, ResourceBudget, Runner, api::*};

static OUTPUT: ScoreSpec = ScoreSpec::new("probe", Direction::Higher);
struct Value;
impl Evaluation for Value {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        std::iter::once(Score::new(&OUTPUT, 1.0))
    }
}
#[derive(Default)]
struct Counts {
    prepared: AtomicUsize,
    evaluated: AtomicUsize,
    pointers: Mutex<Vec<usize>>,
    barrier: Option<Barrier>,
}
#[derive(Clone)]
struct Probe {
    stats: Arc<Counts>,
    fail: bool,
    device: u64,
    bytes_only: bool,
    mutable_only: bool,
}
fn mem(n: u64) -> MemoryFootprint {
    MemoryFootprint::host_only(MemoryAmount::exact(n))
}
fn eval_plan() -> ResourcePlan {
    ResourcePlan::modeled(OperationKind::WarmEvaluate).with_eval_scratch(mem(20))
}
impl Metric for Probe {
    type Output = Value;
    fn id(&self) -> MetricId {
        MetricId::new("probe", Implementation::new("probe", "1", 1))
    }
    fn plan_resources(&self, q: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        if self.bytes_only
            && !matches!(q.reference().layout(),FrameLayoutSpec::Packed(f) if f==&PixelFormat::RGB8_SRGB)
        {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        }
        validate_standard_rgb_spec(q.reference(), (1, 1))?;
        Ok(ResourcePlan::modeled(OperationKind::Evaluate).with_eval_scratch(mem(20)))
    }
    fn evaluate(
        &mut self,
        _: &FrameView<'_>,
        c: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> MetricResult<Value> {
        self.evaluate_shared(c, o)
    }
}
impl PrepareReference for Probe {
    type Prepared = Probe;
    fn plan_prepare(&self, q: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        validate_standard_rgb_spec(q.reference(), (1, 1))?;
        Ok(ResourcePlan::modeled(OperationKind::PrepareReference)
            .with_prepare_peak(mem(110))
            .with_retained(mem(100))
            .with_context_init(MemoryFootprint::new(
                MemoryAmount::exact(3),
                MemoryAmount::exact(self.device),
            )))
    }
    fn warm_reference(&self, r: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Probe> {
        assert!(o.max_threads().is_some());
        self.stats.prepared.fetch_add(1, SeqCst);
        self.track(r);
        Ok(self.clone())
    }
}
impl Probe {
    fn track(&self, v: &FrameView<'_>) {
        let FrameView::Packed(p) = v else { panic!() };
        if self.bytes_only {
            assert_eq!(p.format(), &PixelFormat::RGB8_SRGB);
            assert_eq!(&p.row(0)[..3], &[188, 0, 0]);
        } else if p.format() == &PixelFormat::RGBF32_LINEAR {
            let red = f32::from_ne_bytes(p.row(0)[..4].try_into().unwrap());
            assert_eq!(red.to_bits(), (128.0f32 / 255.0).to_bits());
        }
        self.stats
            .pointers
            .lock()
            .unwrap()
            .push(p.row(0).as_ptr() as usize);
    }
    fn new(s: &Arc<Counts>) -> Self {
        Self {
            stats: s.clone(),
            fail: false,
            device: 0,
            bytes_only: false,
            mutable_only: false,
        }
    }
    fn warm(self) -> Backend<'static> {
        Backend::Warm(Box::new(Erased::new(self).enable_sync()))
    }
}
impl WarmReference for Probe {
    type Output = Value;
    fn plan_eval(&self, _: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        Ok(eval_plan())
    }
    fn evaluate(&mut self, c: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Value> {
        if self.mutable_only {
            self.stats.evaluated.fetch_add(1, SeqCst);
            return Ok(Value);
        }
        self.evaluate_shared(c, o)
    }
    fn evaluate_shared(&self, c: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Value> {
        if self.mutable_only {
            return fail(MetricError::new(ErrorKind::UnsupportedRequest));
        }
        assert!(!o.diagnostics());
        self.track(c);
        if let Some(b) = &self.stats.barrier {
            assert_eq!(o.max_threads().unwrap().get(), 2);
            b.wait();
        }
        let n = self.stats.evaluated.fetch_add(1, SeqCst);
        if self.fail && n == 1 {
            return fail(MetricError::new(ErrorKind::Resource));
        }
        Ok(Value)
    }
}
fn runner(bytes: u64, threads: usize) -> Runner<'static> {
    Runner::new(ResourceBudget::new(bytes, 0, Nz::new(threads).unwrap()))
}
fn frame() -> PixelBuf {
    PixelBuf::new(16, 16, PixelFormat::RGB8_SRGB).unwrap()
}

#[test]
fn shared_cache_two_lanes_and_thread_caps() {
    let counts = Arc::new(Counts {
        barrier: Some(Barrier::new(2)),
        ..Default::default()
    });
    let mut r = runner(143, 4).with_metric(Probe::new(&counts).warm(), vec![]);
    let image = frame();
    let dry = r.plan(&FrameSpec::from_frame(&image.view()), 6).unwrap();
    assert_eq!((dry.lanes(), dry.host_bytes()), (2, 143));
    let seen = AtomicUsize::new(0);
    let plan = r
        .run(
            &image.view(),
            6,
            |_| Ok(image.view()),
            &NoPulse,
            &|_, _, v| {
                assert_eq!(v.primary_score().unwrap().value, 1.0);
                seen.fetch_add(1, SeqCst);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(
        (
            plan.host_bytes(),
            plan.lanes(),
            plan.threads_per_lane().get()
        ),
        (143, 2, 2)
    );
    assert_eq!(counts.prepared.load(SeqCst), 1);
    assert_eq!(seen.load(SeqCst), 6);
}

#[test]
fn budget_fallback_and_runtime_oom_do_not_repeat_delivery() {
    let s = Arc::new(Counts::default());
    let mut gpu = Probe::new(&s);
    gpu.device = 1;
    let mut bad = Probe::new(&s);
    bad.fail = true;
    let cold = || Backend::Cold(Box::new(Erased::new(Probe::new(&s))));
    let f = frame();
    let plan = runner(20, 1)
        .with_metric(bad.clone().warm(), vec![cold()])
        .plan(&FrameSpec::from_frame(&f.view()), 4)
        .unwrap();
    assert_eq!(plan.choices(), &[1]);
    let delivered = Mutex::new(vec![]);
    let plan = runner(200, 1)
        .with_metric(gpu.warm(), vec![bad.warm(), cold()])
        .run(&f.view(), 4, |_| Ok(f.view()), &NoPulse, &|i, _, _| {
            delivered.lock().unwrap().push(i);
            Ok(())
        })
        .unwrap();
    assert_eq!(plan.choices(), &[2]);
    assert_eq!(*delivered.lock().unwrap(), [0, 1, 2, 3]);
    assert_eq!(s.prepared.load(SeqCst), 1);
}

#[test]
fn rgba_conversion_shared_for_reference_and_every_candidate() {
    let s = Arc::new(Counts::default());
    let f = PixelBuf::from_bytes(
        [255, 0, 0, 128].repeat(120),
        10,
        12,
        PixelFormat::RGBA8_SRGB,
    )
    .unwrap();
    let mut r = runner(10000, 1);
    for _ in 0..2 {
        r = r.with_metric(Probe::new(&s).warm(), vec![])
    }
    let byte_counts = Arc::new(Counts::default());
    let mut byte_only = Probe::new(&byte_counts);
    byte_only.bytes_only = true;
    r = r.with_metric(byte_only.warm(), vec![]);
    let plan = r
        .run(&f.view(), 2, |_| Ok(f.view()), &NoPulse, &|_, _, _| Ok(()))
        .unwrap();
    assert_eq!(
        plan.frame_specs()[0].layout(),
        &FrameLayoutSpec::Packed(PixelFormat::RGBF32_LINEAR)
    );
    assert_eq!(
        plan.frame_specs()[2].layout(),
        &FrameLayoutSpec::Packed(PixelFormat::RGB8_SRGB)
    );
    assert_eq!(byte_counts.pointers.lock().unwrap().len(), 3);
    let p = s.pointers.lock().unwrap();
    assert_eq!(p.len(), 6);
    assert!(
        p.as_chunks::<2>()
            .0
            .iter()
            .all(|c| c[0] == c[1] && c[0] != f.row(0).as_ptr() as usize)
    );
}

struct Cancel;
impl Stop for Cancel {
    fn check(&self) -> Result<(), StopReason> {
        Err(StopReason::Cancelled)
    }
}
#[test]
fn cancellation_precedes_preparation_and_loading() {
    let s = Arc::new(Counts::default());
    let err = runner(200, 1)
        .with_metric(Probe::new(&s).warm(), vec![])
        .run::<PixelBuf>(
            &frame().view(),
            1,
            |_| panic!(),
            &StopOnly::new(Cancel),
            &|_, _, _| panic!(),
        )
        .unwrap_err();
    assert!(is_stopped(&err));
    assert_eq!(s.prepared.load(SeqCst), 0);
}

struct Count(AtomicUsize);
impl Stop for Count {
    fn check(&self) -> Result<(), StopReason> {
        Ok(())
    }
}
impl how_far::Report for Count {
    fn advance(&self, n: u64) {
        self.0.fetch_add(n as usize, SeqCst);
    }
}
impl how_far::Pulse for Count {
    fn split(
        &self,
        execution: how_far::Execution,
        parts: &[how_far::PhaseSpec<'_>],
    ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
        NoPulse.split(execution, parts)
    }
}

#[test]
fn mutable_only_cache_is_reused_and_progress_is_counted_once() {
    let s = Arc::new(Counts::default());
    let mut metric = Probe::new(&s);
    metric.mutable_only = true;
    let pulse = Count(AtomicUsize::new(0));
    let f = frame();
    let plan = runner(500, 4)
        .with_metric(metric.warm(), vec![])
        .run(&f.view(), 7, |_| Ok(f.view()), &pulse, &|_, _, _| Ok(()))
        .unwrap();
    assert_eq!(plan.lanes(), 1);
    assert_eq!(s.prepared.load(SeqCst), 1);
    assert_eq!(s.evaluated.load(SeqCst), 7);
    assert_eq!(pulse.0.load(SeqCst), 7);
}

struct InspectLinear {
    saw_extended_p3: Arc<Mutex<bool>>,
    saw_hdr_above_one: Arc<Mutex<bool>>,
}
impl Metric for InspectLinear {
    type Output = Value;
    fn id(&self) -> MetricId {
        MetricId::new(
            "inspect_linear",
            Implementation::new("inspect_linear", "1", 1),
        )
    }
    fn plan_resources(&self, q: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        if q.reference().has_hdr()
            || !matches!(
                q.reference().layout(),
                FrameLayoutSpec::Packed(f) if f == &PixelFormat::RGBF32_LINEAR
            )
        {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        }
        Ok(ResourcePlan::modeled(OperationKind::Evaluate).with_eval_scratch(mem(20)))
    }
    fn evaluate(
        &mut self,
        r: &FrameView<'_>,
        _c: &FrameView<'_>,
        _o: EvalOpts<'_>,
    ) -> MetricResult<Value> {
        let FrameView::Packed(p) = r else {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        };
        assert_eq!(p.format(), &PixelFormat::RGBF32_LINEAR);
        let row = p.row(0);
        let r0 = f32::from_ne_bytes(row[0..4].try_into().unwrap());
        let g0 = f32::from_ne_bytes(row[4..8].try_into().unwrap());
        if r0 > 1.0 && g0 < 0.0 {
            *self.saw_extended_p3.lock().unwrap() = true;
        }
        if r0 > 1.0 && g0 > 1.0 {
            *self.saw_hdr_above_one.lock().unwrap() = true;
        }
        Ok(Value)
    }
}

struct InspectNativePq {
    accept_f32_only: bool,
    saw_pq_with_hdr_meta: Arc<Mutex<bool>>,
}
impl Metric for InspectNativePq {
    type Output = Value;
    fn id(&self) -> MetricId {
        MetricId::new("inspect_pq", Implementation::new("inspect_pq", "1", 1))
    }
    fn plan_resources(&self, q: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let FrameLayoutSpec::Packed(fmt) = q.reference().layout() else {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        };
        let layout_ok = if self.accept_f32_only {
            fmt.layout() == zenpixels::SampleLayout::RGBF32
        } else {
            fmt.layout() == zenpixels::SampleLayout::RGB16
        };
        if !layout_ok || fmt.color().transfer() != Some(zenpixels::Transfer::Pq) {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        }
        Ok(ResourcePlan::modeled(OperationKind::Evaluate).with_eval_scratch(mem(20)))
    }
    fn evaluate(
        &mut self,
        r: &FrameView<'_>,
        _c: &FrameView<'_>,
        _o: EvalOpts<'_>,
    ) -> MetricResult<Value> {
        let FrameView::Packed(p) = r else {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        };
        assert_eq!(p.format().color().transfer(), Some(zenpixels::Transfer::Pq));
        if !r.hdr().is_empty() {
            *self.saw_pq_with_hdr_meta.lock().unwrap() = true;
        }
        Ok(Value)
    }
}

#[test]
fn display_p3_preserves_unclamped_extended_linear_bt709() {
    let p3_fmt = PixelFormat::new(
        zenpixels::SampleLayout::RGB8,
        zenpixels::ColorSpace::rgb(
            zenpixels::Primaries::DisplayP3,
            zenpixels::Transfer::Srgb,
            zenpixels::SignalRange::Full,
            zenpixels::AlphaMode::None,
            None,
        ),
    )
    .unwrap();
    // Saturated Display P3 red maps to linear BT.709 R > 1.0 and G < 0.0.
    let f = PixelBuf::from_bytes([255, 0, 0].repeat(64), 8, 8, p3_fmt).unwrap();
    let saw_p3 = Arc::new(Mutex::new(false));
    let saw_hdr = Arc::new(Mutex::new(false));
    let metric = Backend::Cold(Box::new(Erased::new(InspectLinear {
        saw_extended_p3: saw_p3.clone(),
        saw_hdr_above_one: saw_hdr,
    })));
    let mut r = runner(100_000, 1).with_metric(metric, vec![]);
    r.run(&f.view(), 1, |_| Ok(f.view()), &NoPulse, &|_, _, _| Ok(()))
        .unwrap();
    assert!(
        *saw_p3.lock().unwrap(),
        "Display P3 must not clip out-of-sRGB linear channels"
    );
}

#[test]
fn hdr_pq_native_widening_and_explicit_diffuse_white_anchor() {
    let pq_fmt = PixelFormat::new(
        zenpixels::SampleLayout::RGB16,
        zenpixels::ColorSpace::rgb(
            zenpixels::Primaries::DisplayP3,
            zenpixels::Transfer::Pq,
            zenpixels::SignalRange::Full,
            zenpixels::AlphaMode::None,
            None,
        ),
    )
    .unwrap();
    let hdr = zenpixels::HdrMetadata::new(Some(zenpixels::ContentLightLevel::new(1000, 400)), None);
    // PQ code 49152 (~0.75) is > 1000 nits, well above BT.2408 diffuse white (203 nits).
    let pixels: Vec<u8> = [49_152u16; 3]
        .into_iter()
        .flat_map(u16::to_ne_bytes)
        .cycle()
        .take(8 * 8 * 6)
        .collect();
    let f = PixelBuf::from_bytes(pixels, 8, 8, pq_fmt)
        .unwrap()
        .with_hdr(hdr);

    // 1. Native RGB16 PQ passes through zero-copy with HdrMetadata intact.
    let saw_native = Arc::new(Mutex::new(false));
    let mut r_native = runner(100_000, 1).with_metric(
        Backend::Cold(Box::new(Erased::new(InspectNativePq {
            accept_f32_only: false,
            saw_pq_with_hdr_meta: saw_native.clone(),
        }))),
        vec![],
    );
    let plan_native = r_native
        .run(&f.view(), 1, |_| Ok(f.view()), &NoPulse, &|_, _, _| Ok(()))
        .unwrap();
    assert_eq!(
        plan_native.frame_specs()[0].layout(),
        &FrameLayoutSpec::Packed(f.format().clone())
    );
    assert!(*saw_native.lock().unwrap());

    // 2. F32-only PQ metric receives lossless RGB16 -> RGBF32 same-color-space widening + HdrMetadata.
    let saw_wide = Arc::new(Mutex::new(false));
    let mut r_wide = runner(100_000, 1).with_metric(
        Backend::Cold(Box::new(Erased::new(InspectNativePq {
            accept_f32_only: true,
            saw_pq_with_hdr_meta: saw_wide.clone(),
        }))),
        vec![],
    );
    let plan_wide = r_wide
        .run(&f.view(), 1, |_| Ok(f.view()), &NoPulse, &|_, _, _| Ok(()))
        .unwrap();
    assert!(matches!(
        plan_wide.frame_specs()[0].layout(),
        FrameLayoutSpec::Packed(fmt)
            if fmt.layout() == zenpixels::SampleLayout::RGBF32
                && fmt.color().transfer() == Some(zenpixels::Transfer::Pq)
    ));
    assert!(*saw_wide.lock().unwrap());

    // 3. Linear-only metric FAILS CLOSED on HDR without explicit hdr_diffuse_white.
    let mut r_unanchored = runner(100_000, 1).with_metric(
        Backend::Cold(Box::new(Erased::new(InspectLinear {
            saw_extended_p3: Arc::new(Mutex::new(false)),
            saw_hdr_above_one: Arc::new(Mutex::new(false)),
        }))),
        vec![],
    );
    assert_eq!(
        r_unanchored
            .run(&f.view(), 1, |_| Ok(f.view()), &NoPulse, &|_, _, _| Ok(()))
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );

    // 4. With explicit BT.2408 diffuse white, linear-only metric receives HDR highlights (> 1.0).
    let saw_hdr = Arc::new(Mutex::new(false));
    let mut r_anchored = runner(100_000, 1)
        .with_hdr_diffuse_white(zenpixels::DiffuseWhite::BT2408)
        .with_metric(
            Backend::Cold(Box::new(Erased::new(InspectLinear {
                saw_extended_p3: Arc::new(Mutex::new(false)),
                saw_hdr_above_one: saw_hdr.clone(),
            }))),
            vec![],
        );
    r_anchored
        .run(&f.view(), 1, |_| Ok(f.view()), &NoPulse, &|_, _, _| Ok(()))
        .unwrap();
    assert!(*saw_hdr.lock().unwrap());
}

struct InspectNativePqDetailed {
    accept_f32_only: bool,
    ref_ptrs: Arc<Mutex<Vec<usize>>>,
    cand_ptrs: Arc<Mutex<Vec<usize>>>,
    first_rgb_f32: Arc<Mutex<Option<[f32; 3]>>>,
    saw_ref_hdr: Arc<Mutex<bool>>,
}
impl Metric for InspectNativePqDetailed {
    type Output = Value;
    fn id(&self) -> MetricId {
        MetricId::new(
            "inspect_pq_detailed",
            Implementation::new("inspect_pq_detailed", "1", 1),
        )
    }
    fn plan_resources(&self, q: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let FrameLayoutSpec::Packed(fmt) = q.reference().layout() else {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        };
        let layout_ok = if self.accept_f32_only {
            fmt.layout() == zenpixels::SampleLayout::RGBF32
        } else {
            fmt.layout() == zenpixels::SampleLayout::RGB16
        };
        if !layout_ok
            || fmt.color().transfer() != Some(zenpixels::Transfer::Pq)
            || fmt.color().alpha() != zenpixels::AlphaMode::None
        {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        }
        Ok(ResourcePlan::modeled(OperationKind::Evaluate).with_eval_scratch(mem(20)))
    }
    fn evaluate(
        &mut self,
        r: &FrameView<'_>,
        c: &FrameView<'_>,
        _o: EvalOpts<'_>,
    ) -> MetricResult<Value> {
        let (FrameView::Packed(rp), FrameView::Packed(cp)) = (r, c) else {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        };
        assert_eq!(
            rp.format().color().transfer(),
            Some(zenpixels::Transfer::Pq)
        );
        assert_eq!(
            cp.format().color().transfer(),
            Some(zenpixels::Transfer::Pq)
        );
        assert_eq!(rp.format().color().alpha(), zenpixels::AlphaMode::None);
        assert_eq!(cp.format().color().alpha(), zenpixels::AlphaMode::None);
        self.ref_ptrs
            .lock()
            .unwrap()
            .push(rp.row(0).as_ptr() as usize);
        self.cand_ptrs
            .lock()
            .unwrap()
            .push(cp.row(0).as_ptr() as usize);
        if rp.format().layout() == zenpixels::SampleLayout::RGBF32 {
            let row = rp.row(0);
            let rgb = [
                f32::from_ne_bytes(row[0..4].try_into().unwrap()),
                f32::from_ne_bytes(row[4..8].try_into().unwrap()),
                f32::from_ne_bytes(row[8..12].try_into().unwrap()),
            ];
            *self.first_rgb_f32.lock().unwrap() = Some(rgb);
        }
        if !r.hdr().is_empty() {
            *self.saw_ref_hdr.lock().unwrap() = true;
        }
        Ok(Value)
    }
}

#[test]
fn hdr_opaque_alpha_widens_losslessly_without_diffuse_white() {
    let rgba_opaque_pq = PixelFormat::new(
        zenpixels::SampleLayout::RGBA16,
        zenpixels::ColorSpace::rgb(
            zenpixels::Primaries::DisplayP3,
            zenpixels::Transfer::Pq,
            zenpixels::SignalRange::Full,
            zenpixels::AlphaMode::Opaque,
            None,
        ),
    )
    .unwrap();
    let hdr = zenpixels::HdrMetadata::new(Some(zenpixels::ContentLightLevel::new(1000, 400)), None);
    let pixels: Vec<u8> = [49_152u16, 32_768u16, 16_384u16, 65_535u16]
        .into_iter()
        .flat_map(u16::to_ne_bytes)
        .cycle()
        .take(8 * 8 * 8)
        .collect();
    let f = PixelBuf::from_bytes(pixels, 8, 8, rgba_opaque_pq)
        .unwrap()
        .with_hdr(hdr.clone());

    let first_rgb = Arc::new(Mutex::new(None));
    let saw_ref_hdr = Arc::new(Mutex::new(false));
    let mut r = runner(100_000, 1).with_metric(
        Backend::Cold(Box::new(Erased::new(InspectNativePqDetailed {
            accept_f32_only: true,
            ref_ptrs: Arc::new(Mutex::new(Vec::new())),
            cand_ptrs: Arc::new(Mutex::new(Vec::new())),
            first_rgb_f32: first_rgb.clone(),
            saw_ref_hdr: saw_ref_hdr.clone(),
        }))),
        vec![],
    );

    let dry = r.plan(&FrameSpec::from_frame(&f.view()), 1).unwrap();
    assert!(matches!(
        dry.frame_specs()[0].layout(),
        FrameLayoutSpec::Packed(fmt)
            if fmt.layout() == zenpixels::SampleLayout::RGBF32
                && fmt.color().transfer() == Some(zenpixels::Transfer::Pq)
                && fmt.color().alpha() == zenpixels::AlphaMode::None
    ));

    // Runtime execution must agree with plan() without requiring hdr_diffuse_white.
    r.run(&f.view(), 1, |_| Ok(f.view()), &NoPulse, &|_, _, _| Ok(()))
        .unwrap();
    let got = first_rgb.lock().unwrap().expect("must deliver RGBF32 PQ");
    assert!((got[0] - 49_152.0 / 65_535.0).abs() < 1e-6);
    assert!((got[1] - 32_768.0 / 65_535.0).abs() < 1e-6);
    assert!((got[2] - 16_384.0 / 65_535.0).abs() < 1e-6);
    assert!(*saw_ref_hdr.lock().unwrap());

    // Straight (non-opaque) alpha must NEVER be silently discarded on HDR widening.
    let rgba_straight_pq = PixelFormat::new(
        zenpixels::SampleLayout::RGBA16,
        zenpixels::ColorSpace::rgb(
            zenpixels::Primaries::DisplayP3,
            zenpixels::Transfer::Pq,
            zenpixels::SignalRange::Full,
            zenpixels::AlphaMode::Straight,
            None,
        ),
    )
    .unwrap();
    let straight_pixels: Vec<u8> = [49_152u16, 32_768u16, 16_384u16, 32_768u16]
        .into_iter()
        .flat_map(u16::to_ne_bytes)
        .cycle()
        .take(8 * 8 * 8)
        .collect();
    let f_straight = PixelBuf::from_bytes(straight_pixels, 8, 8, rgba_straight_pq)
        .unwrap()
        .with_hdr(hdr);
    assert_eq!(
        r.run(
            &f_straight.view(),
            1,
            |_| Ok(f_straight.view()),
            &NoPulse,
            &|_, _, _| Ok(()),
        )
        .unwrap_err()
        .error()
        .kind(),
        ErrorKind::UnsupportedInput
    );
}

#[test]
fn hdr_native_zero_copy_allows_asymmetric_clli_metadata() {
    let pq_fmt = PixelFormat::new(
        zenpixels::SampleLayout::RGB16,
        zenpixels::ColorSpace::rgb(
            zenpixels::Primaries::DisplayP3,
            zenpixels::Transfer::Pq,
            zenpixels::SignalRange::Full,
            zenpixels::AlphaMode::None,
            None,
        ),
    )
    .unwrap();
    let hdr = zenpixels::HdrMetadata::new(Some(zenpixels::ContentLightLevel::new(1000, 400)), None);
    let pixels: Vec<u8> = [32_000u16; 3]
        .into_iter()
        .flat_map(u16::to_ne_bytes)
        .cycle()
        .take(8 * 8 * 6)
        .collect();
    let with_clli = PixelBuf::from_bytes(pixels.clone(), 8, 8, pq_fmt.clone())
        .unwrap()
        .with_hdr(hdr.clone());
    let without_clli = PixelBuf::from_bytes(pixels, 8, 8, pq_fmt).unwrap();

    // Both directions (ref has cLLI / cand lacks cLLI, and vice-versa) pass zero-copy.
    for (r_img, c_img) in [(&with_clli, &without_clli), (&without_clli, &with_clli)] {
        let ref_ptrs = Arc::new(Mutex::new(Vec::new()));
        let cand_ptrs = Arc::new(Mutex::new(Vec::new()));
        let mut r = runner(100_000, 1).with_metric(
            Backend::Cold(Box::new(Erased::new(InspectNativePqDetailed {
                accept_f32_only: false,
                ref_ptrs: ref_ptrs.clone(),
                cand_ptrs: cand_ptrs.clone(),
                first_rgb_f32: Arc::new(Mutex::new(None)),
                saw_ref_hdr: Arc::new(Mutex::new(false)),
            }))),
            vec![],
        );
        r.run(
            &r_img.view(),
            1,
            |_| Ok(c_img.view()),
            &NoPulse,
            &|_, _, _| Ok(()),
        )
        .unwrap();
        assert_eq!(
            ref_ptrs.lock().unwrap().as_slice(),
            &[r_img.row(0).as_ptr() as usize]
        );
        assert_eq!(
            cand_ptrs.lock().unwrap().as_slice(),
            &[c_img.row(0).as_ptr() as usize]
        );
    }

    // SDR frames carrying stray HDR metadata must still fail closed.
    let sdr_ref =
        PixelBuf::from_bytes([188, 0, 0].repeat(16 * 16), 16, 16, PixelFormat::RGB8_SRGB).unwrap();
    let sdr_stray_hdr =
        PixelBuf::from_bytes([188, 0, 0].repeat(16 * 16), 16, 16, PixelFormat::RGB8_SRGB)
            .unwrap()
            .with_hdr(hdr.clone());
    let s = Arc::new(Counts::default());
    let mut byte_only = Probe::new(&s);
    byte_only.bytes_only = true;
    let mut r_sdr = runner(100_000, 1).with_metric(byte_only.warm(), vec![]);
    assert_eq!(
        r_sdr
            .run(
                &sdr_ref.view(),
                1,
                |_| Ok(sdr_stray_hdr.view()),
                &NoPulse,
                &|_, _, _| Ok(()),
            )
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );

    // Unanchored linear frames carrying stray HDR metadata must also fail closed without anchor.
    let lin_bytes: Vec<u8> = [0.5f32; 3]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .cycle()
        .take(8 * 8 * 12)
        .collect();
    let lin_ref =
        PixelBuf::from_bytes(lin_bytes.clone(), 8, 8, PixelFormat::RGBF32_LINEAR).unwrap();
    let lin_stray_hdr = PixelBuf::from_bytes(lin_bytes, 8, 8, PixelFormat::RGBF32_LINEAR)
        .unwrap()
        .with_hdr(hdr);
    let mut r_lin = runner(100_000, 1).with_metric(
        Backend::Cold(Box::new(Erased::new(InspectLinear {
            saw_extended_p3: Arc::new(Mutex::new(false)),
            saw_hdr_above_one: Arc::new(Mutex::new(false)),
        }))),
        vec![],
    );
    assert_eq!(
        r_lin
            .run(
                &lin_ref.view(),
                1,
                |_| Ok(lin_stray_hdr.view()),
                &NoPulse,
                &|_, _, _| Ok(()),
            )
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );
}
