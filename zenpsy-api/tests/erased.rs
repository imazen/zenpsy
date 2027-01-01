use std::{cell::Cell, rc::Rc};
use zenpsy_api::{
    zenpixels::{PixelView, formats},
    *,
};

#[derive(Debug)]
struct NativeA {
    values: [f64; 2],
    // Local state and diagnostics survive without Send/Sync or array copies.
    local: Rc<u32>,
    map: Option<Box<[f32]>>,
}
impl Evaluation for NativeA {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        static SPECS: [ScoreSpec; 2] = [
            ScoreSpec::new("max", Direction::Lower),
            ScoreSpec::new("p3", Direction::Lower),
        ];
        SPECS.iter().zip(self.values).map(|(s, v)| Score::new(s, v))
    }
}
struct A<'a> {
    label: &'a str,
    cold: Rc<Cell<usize>>,
    preparations: Rc<Cell<usize>>,
    map_pointer: Rc<Cell<*const f32>>,
}
fn sum(r: &FrameView<'_>) -> u64 {
    (0..packed(r).height())
        .flat_map(|y| packed(r).row(y))
        .map(|&v| u64::from(v))
        .sum()
}
impl A<'_> {
    fn result(
        &self,
        reference: u64,
        d: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<NativeA> {
        opts.checkpoint()?;
        let map = opts
            .diagnostics()
            .then(|| vec![1.0f32, 2.0, 3.0, 4.0].into_boxed_slice());
        if let Some(map) = &map {
            self.map_pointer.set(map.as_ptr());
        }
        Ok(NativeA {
            values: [reference as f64, sum(d) as f64],
            local: Rc::new(17),
            map,
        })
    }
}
impl Metric for A<'_> {
    type Output = NativeA;
    fn id(&self) -> MetricId {
        MetricId::new("a", Implementation::new("control", "1", 1)).with_config("label", self.label)
    }
    fn evaluate(
        &mut self,
        r: &FrameView<'_>,
        d: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<NativeA> {
        self.cold.set(self.cold.get() + 1);
        self.result(sum(r), d, opts)
    }
}
struct PreparedA {
    scorer: A<'static>,
    reference: u64,
}
impl PrepareReference for A<'_> {
    type Prepared = PreparedA;
    fn warm_reference(
        &self,
        r: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        opts.checkpoint()?;
        self.preparations.set(self.preparations.get() + 1);
        Ok(PreparedA {
            scorer: A {
                label: "prepared",
                cold: self.cold.clone(),
                preparations: self.preparations.clone(),
                map_pointer: self.map_pointer.clone(),
            },
            reference: sum(r),
        })
    }
}
impl WarmReference for PreparedA {
    type Output = NativeA;
    fn evaluate(&mut self, d: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<NativeA> {
        self.scorer.result(self.reference, d, opts)
    }
}
struct B;
#[derive(Debug)]
struct NativeB(f64);
impl Evaluation for NativeB {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        static SPEC: ScoreSpec = ScoreSpec::new("quality", Direction::Higher);
        core::iter::once(Score::new(&SPEC, self.0))
    }
}
impl Metric for B {
    type Output = NativeB;
    fn id(&self) -> MetricId {
        MetricId::new("b", Implementation::new("control", "1", 1))
    }
    fn evaluate(
        &mut self,
        _: &FrameView<'_>,
        _: &FrameView<'_>,
        _: EvalOpts<'_>,
    ) -> MetricResult<NativeB> {
        Ok(NativeB(3.5))
    }
}
fn view(rows: u32) -> FrameView<'static> {
    FrameView::Packed(
        PixelView::new(
            &[1, 2, 3, 4, 5, 6, 255, 255, 255, 7, 8, 9, 10, 11, 12],
            2,
            rows,
            9,
            &formats::RGB8_SRGB,
        )
        .unwrap(),
    )
}
fn a<'a>(label: &'a str) -> A<'a> {
    A {
        label,
        cold: Rc::new(Cell::new(0)),
        preparations: Rc::new(Cell::new(0)),
        map_pointer: Rc::new(Cell::new(core::ptr::null())),
    }
}

#[test]
fn heterogeneous_stack_runs_every_metric_and_keeps_original_native_data() {
    let label = String::from("borrowed config");
    let first = a(&label);
    let cold = first.cold.clone();
    let pointer = first.map_pointer.clone();
    let mut metrics: [Box<DynMetric<'_>>; 2] = [
        Box::new(Erased::new(Erased::new(Box::new(first)))),
        Box::new(Erased::new(B)),
    ];
    let mut families = Vec::new();
    for metric in &mut metrics {
        families.push(metric.id().family());
        let result = score(
            metric,
            &view(2),
            &view(2),
            EvalOpts::new().with_native_map(),
        )
        .unwrap();
        if metric.id().family() == "a" {
            let n = result.native::<NativeA>().unwrap();
            assert_eq!(*n.local, 17);
            assert_eq!(n.map.as_ref().unwrap().as_ptr(), pointer.get());
            assert_eq!(
                result
                    .scores()
                    .map(|s| (s.spec.key(), s.value))
                    .collect::<Vec<_>>(),
                [("max", 78.0), ("p3", 78.0)]
            );
            assert!(
                result.native::<ErasedEvaluation>().is_none(),
                "repeated erasure must flatten"
            );
            assert!(result.native::<NativeB>().is_none());
        } else {
            assert_eq!(result.native::<NativeB>().unwrap().0, 3.5);
        }
    }
    assert_eq!(families, ["a", "b"]);
    assert_eq!(cold.get(), 1);
}
#[test]
fn prepared_object_owns_state_geometry_and_fresh_controls() {
    let label = String::from("prepared borrowed config");
    let first = a(&label);
    let cold = first.cold.clone();
    let preparations = first.preparations.clone();
    let mut metrics: Vec<Box<dyn DynPrepareReference + '_>> =
        vec![Box::new(Erased::new(Erased::new(Box::new(first))))];
    for metric in &mut metrics {
        let mut warm = metric
            .warm_reference_erased(&view(2), EvalOpts::new())
            .unwrap();
        let error = warm.evaluate(&view(1), EvalOpts::new()).err().unwrap();
        assert_eq!(error.error().kind(), ErrorKind::DimensionMismatch);
        let error = warm
            .evaluate(&view(2), EvalOpts::new().with_max_pixels(3))
            .err()
            .unwrap();
        assert_eq!(error.error().kind(), ErrorKind::Resource);
        let plain = warm.evaluate(&view(2), EvalOpts::new()).unwrap();
        assert!(plain.native::<NativeA>().unwrap().map.is_none());
        let diagnostic = warm
            .evaluate(&view(2), EvalOpts::new().with_native_map())
            .unwrap();
        assert!(diagnostic.native::<NativeA>().unwrap().map.is_some());
        assert_eq!(
            plain
                .scores()
                .map(|s| s.value.to_bits())
                .collect::<Vec<_>>(),
            diagnostic
                .scores()
                .map(|s| s.value.to_bits())
                .collect::<Vec<_>>()
        );
    }
    assert_eq!(cold.get(), 0);
    assert_eq!(preparations.get(), 1);
}
#[test]
fn checked_generic_code_accepts_erased_trait_objects_without_another_wrapper() {
    let mut metric: Box<DynMetric<'_>> = Box::new(Erased::new(B));
    let out = score(metric.as_mut(), &view(2), &view(2), EvalOpts::new()).unwrap();
    assert_eq!(out.native::<NativeB>().unwrap().0, 3.5);
}

#[test]
fn erased_checked_scoring_visits_each_output_set_without_boxed_iterators() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct V(Arc<AtomicUsize>);
    static SPEC: ScoreSpec = ScoreSpec::new("native", Direction::Lower);
    impl Evaluation for V {
        fn scores(&self) -> impl Iterator<Item = Score<'_>> {
            self.0.fetch_add(1, Ordering::SeqCst);
            std::iter::once(Score::new(&SPEC, 0.0))
        }
        fn visit_scores<'a>(&'a self, f: &mut dyn FnMut(Score<'a>)) {
            f(Score::new(&SPEC, 0.0));
        }
    }
    struct M(Arc<AtomicUsize>);
    impl Metric for M {
        type Output = V;
        fn id(&self) -> MetricId {
            MetricId::new("visitor-control", Implementation::new("test", "1", 1))
        }
        fn evaluate(
            &mut self,
            _: &FrameView<'_>,
            _: &FrameView<'_>,
            _: EvalOpts<'_>,
        ) -> MetricResult<V> {
            Ok(V(self.0.clone()))
        }
    }
    let calls = Arc::new(AtomicUsize::new(0));
    let mut metric = Erased::new(Erased::new(M(calls.clone())));
    let output = score(&mut metric, &view(2), &view(2), EvalOpts::new()).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(output.scores().next().unwrap().value, 0.0);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

fn packed<'a, 'b>(f: &'b FrameView<'a>) -> &'b PixelView<'a> {
    let FrameView::Packed(p) = f else {
        panic!("packed test fixture")
    };
    p
}

#[test]
fn box_warm_reference_forwards_evaluate_shared_and_preferred_format() {
    struct SharedMetric;
    struct SharedPrepared(u64);
    impl Metric for SharedMetric {
        type Output = NativeB;
        fn id(&self) -> MetricId {
            MetricId::new("shared", Implementation::new("test", "1", 1))
        }
        fn preferred_input_format(&self) -> InputFormatPreference {
            InputFormatPreference::LinearRgbF32Planar
        }
        fn evaluate(
            &mut self,
            r: &FrameView<'_>,
            d: &FrameView<'_>,
            _: EvalOpts<'_>,
        ) -> MetricResult<NativeB> {
            Ok(NativeB((sum(r) + sum(d)) as f64))
        }
    }
    impl PrepareReference for SharedMetric {
        type Prepared = SharedPrepared;
        fn warm_reference(
            &self,
            r: &FrameView<'_>,
            _: EvalOpts<'_>,
        ) -> MetricResult<SharedPrepared> {
            Ok(SharedPrepared(sum(r)))
        }
    }
    impl WarmReference for SharedPrepared {
        type Output = NativeB;
        fn evaluate(&mut self, d: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<NativeB> {
            self.evaluate_shared(d, o)
        }
        fn evaluate_shared(&self, d: &FrameView<'_>, _: EvalOpts<'_>) -> MetricResult<NativeB> {
            Ok(NativeB((self.0 + sum(d)) as f64))
        }
    }

    fn call_via_warm_trait<W: WarmReference>(w: &W, d: &FrameView<'_>) -> f64 {
        let mut out = -1.0;
        w.with_evaluation_shared(d, EvalOpts::new(), &mut |e| {
            out = e.primary_score().unwrap().value;
            Ok(())
        })
        .unwrap();
        let owned = w.evaluate_shared(d, EvalOpts::new()).unwrap();
        assert_eq!(owned.primary_score().unwrap().value, out);
        out
    }

    let boxed_metric: Box<DynMetric<'_>> = Box::new(Erased::new(SharedMetric));
    assert_eq!(
        boxed_metric.preferred_input_format(),
        InputFormatPreference::LinearRgbF32Planar
    );

    let factory: Box<dyn DynPrepareReference> = Box::new(Erased::new(SharedMetric).enable_sync());
    let warm: Box<dyn DynWarmReference + Send + Sync> = factory
        .warm_reference_erased_sync(&view(2), EvalOpts::new())
        .unwrap()
        .unwrap();
    // Calls WarmReference::evaluate_shared & with_evaluation_shared through Box<P> impl directly.
    assert_eq!(call_via_warm_trait(&warm, &view(2)), 156.0);
}

#[test]
fn direct_multi_codec_reuse_via_mut_ref_shared_ref_arc_and_model_id() {
    struct NonCloneRdoMetric;
    struct SharedPrep(u64);

    impl Metric for NonCloneRdoMetric {
        type Output = NativeB;
        fn id(&self) -> MetricId {
            MetricId::new("zensim-c", Implementation::new("test", "0.1.0", 1))
                .with_variant("rdo-1")
                .with_model_id("rdo-1#0123456789abcdef")
        }
        fn evaluate(
            &mut self,
            r: &FrameView<'_>,
            d: &FrameView<'_>,
            _: EvalOpts<'_>,
        ) -> MetricResult<NativeB> {
            Ok(NativeB((sum(r) + sum(d)) as f64))
        }
    }
    impl PrepareReference for NonCloneRdoMetric {
        type Prepared = SharedPrep;
        fn warm_reference(&self, r: &FrameView<'_>, _: EvalOpts<'_>) -> MetricResult<SharedPrep> {
            Ok(SharedPrep(sum(r)))
        }
    }
    impl WarmReference for SharedPrep {
        type Output = NativeB;
        fn evaluate(&mut self, d: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<NativeB> {
            self.evaluate_shared(d, o)
        }
        fn evaluate_shared(&self, d: &FrameView<'_>, _: EvalOpts<'_>) -> MetricResult<NativeB> {
            Ok(NativeB((self.0 + sum(d)) as f64))
        }
    }

    // Simulates a codec that takes `M: PrepareReference` by value (e.g. `PsyLoopMetric::new`).
    fn codec_taking_metric_by_value<M: PrepareReference>(
        metric: M,
        r: &FrameView<'_>,
        d: &FrameView<'_>,
    ) -> (Option<String>, f64) {
        let mut prep = prepare_reference(&metric, r, EvalOpts::new()).unwrap();
        let mid = prep.metric_id().model_id().map(str::to_owned);
        let ev = prep.score(d, EvalOpts::new()).unwrap();
        (mid, ev.primary_score().unwrap().value)
    }

    // Simulates a codec taking any `W: WarmReference` by value against one shared reference cache.
    fn codec_taking_warm_by_value<W: WarmReference>(mut warm: W, d: &FrameView<'_>) -> f64 {
        warm.evaluate(d, EvalOpts::new())
            .unwrap()
            .primary_score()
            .unwrap()
            .value
    }

    let r = view(2);
    let d = view(2);

    // 1. One non-Clone metric passed by `&mut` directly into two independent by-value codecs.
    let mut metric = NonCloneRdoMetric;
    assert_eq!(metric.id().model_id(), Some("rdo-1#0123456789abcdef"));
    assert!(metric.id().to_string().contains("@rdo-1#0123456789abcdef"));
    let (m1, s1) = codec_taking_metric_by_value(&mut metric, &r, &d);
    let (m2, s2) = codec_taking_metric_by_value(&mut metric, &r, &d);
    assert_eq!(m1.as_deref(), Some("rdo-1#0123456789abcdef"));
    assert_eq!(m1, m2);
    assert_eq!(s1, 156.0);
    assert_eq!(s2, 156.0);

    // 2. One PreparedReference reused via `&mut`, `&`, and `Arc` across multiple codecs.
    let mut prep = prepare_reference(&metric, &r, EvalOpts::new()).unwrap();
    assert_eq!(prep.metric_id().variant(), Some("rdo-1"));
    assert_eq!(prep.metric_id().model_id(), Some("rdo-1#0123456789abcdef"));
    assert_eq!(codec_taking_warm_by_value(&mut prep, &d), 156.0);
    assert_eq!(codec_taking_warm_by_value(&prep, &d), 156.0);

    let shared = std::sync::Arc::new(prep);
    assert_eq!(
        codec_taking_warm_by_value(std::sync::Arc::clone(&shared), &d),
        156.0
    );
    assert_eq!(
        codec_taking_warm_by_value(std::sync::Arc::clone(&shared), &d),
        156.0
    );
}
