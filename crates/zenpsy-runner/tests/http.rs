#![cfg(feature = "http")]
#[path = "../../../tests/server.rs"]
mod server;
use server::Server;
use std::{
    num::NonZeroUsize as Nz,
    thread,
    time::{Duration, SystemTime},
};
use zenpsy_runner::{
    cache::DiskCache,
    range::{Http, Options, Source},
};

fn source(server: &Server, dir: &tempfile::TempDir, prefetch: u64) -> Source {
    let cache = DiskCache::open(dir.path(), 96).unwrap();
    Source::new(
        Http::open(&server.url()).unwrap(),
        cache,
        Options::new(prefetch, 128, Nz::new(2).unwrap()).with_coalescing(4, 64),
    )
    .unwrap()
}
fn check(src: &Source, offset: u64, n: usize) {
    let mut buf = vec![0; n];
    src.read(offset, &mut buf).unwrap();
    assert_eq!(
        buf,
        (offset..offset + n as u64)
            .map(|x| x as u8)
            .collect::<Vec<_>>()
    )
}

#[test]
fn coalescing_and_sequential_fallback() {
    for ranges in [true, false] {
        let server = Server::new((0..=255).collect(), ranges, 0);
        let tmp = tempfile::tempdir().unwrap();
        let src = source(&server, &tmp, 96);
        let spans = [20..28, 30..40, 44..48];
        assert_eq!(src.schedule(spans.clone()).unwrap(), vec![20..48]);
        src.predict(spans).unwrap();
        check(&src, 20, 8);
        check(&src, 30, 10);
        check(&src, 44, 4);
        if ranges {
            assert_eq!(server.stats(), (2, 29));
            let tmp2 = tempfile::tempdir().unwrap();
            let plain = source(&server, &tmp2, 0);
            let before = server.stats().0;
            check(&plain, 20, 8);
            check(&plain, 30, 10);
            check(&plain, 44, 4);
            assert_eq!(server.stats().0 - before, 3);
        } else {
            assert_eq!(server.stats().0, 1);
            check(&src, 4, 12);
            assert_eq!(server.stats().0, 2);
        }
        check(&src, 50, 199);
        assert!(src.read(250, &mut [0; 7]).is_err());
    }
}

#[test]
fn latency_is_hidden_by_compute() {
    let server = Server::new((0..=255).collect(), true, 35);
    let measure = |ahead| {
        let tmp = tempfile::tempdir().unwrap();
        let src = source(&server, &tmp, 32);
        let probes_and_prior_reads = server.stats().0;
        let mut observed_lookahead = false;
        let start = SystemTime::now();
        if ahead {
            src.predict((0..6).map(|i| i * 40..i * 40 + 32)).unwrap()
        }
        for i in 0..6 {
            check(&src, i * 40, 32);
            thread::sleep(Duration::from_millis(35));
            // The next GET must reach the server before we ask for its data.
            observed_lookahead |= server.stats().0 > probes_and_prior_reads + i as usize + 1;
        }
        let elapsed = start.elapsed().unwrap();
        assert_eq!(observed_lookahead, ahead);
        elapsed
    };
    let serial = measure(false);
    let pipeline = measure(true);
    println!("6 requests + compute at 35 ms each, serial {serial:?}, pipelined {pipeline:?}");
    assert_eq!(server.stats().0, 14);
    assert!(pipeline < serial.mul_f64(0.85));
}

#[test]
fn interrupted_http_wait_keeps_worker_owned() {
    use how_far::{Stop, StopOnly, StopReason};
    struct Deadline(SystemTime);
    impl Stop for Deadline {
        fn check(&self) -> Result<(), StopReason> {
            if SystemTime::now() >= self.0 {
                Err(StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }
    let server = Server::new((0..=255).collect(), true, 80);
    let tmp = tempfile::tempdir().unwrap();
    let src = source(&server, &tmp, 32);
    let deadline = SystemTime::now() + Duration::from_millis(10);
    let err = src
        .read_with_pulse(0, &mut [0; 8], &StopOnly::new(Deadline(deadline)))
        .unwrap_err();
    let delay = deadline.elapsed().unwrap();
    assert_eq!(err.error().kind(), std::io::ErrorKind::Interrupted);
    assert!(delay <= Duration::from_millis(20), "{delay:?}");
    println!("delayed response cancellation latency {delay:?}");
    check(&src, 0, 8);
    assert_eq!(server.stats().0, 2);
}

#[test]
fn concurrent_window_respects_payload_and_quota_across_sources() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::SeqCst},
    };
    use zenpsy_runner::range::RangeTransport;
    #[derive(Default)]
    struct Stats {
        active: AtomicUsize,
        peak: AtomicUsize,
        calls: AtomicUsize,
    }
    struct Object(Arc<Stats>, &'static str);
    impl RangeTransport for Object {
        fn identity(&self) -> &str {
            self.1
        }
        fn size(&self) -> u64 {
            1024
        }
        fn read(&self, start: u64, out: &mut [u8]) -> std::io::Result<()> {
            let n = self.0.active.fetch_add(1, SeqCst) + 1;
            self.0.peak.fetch_max(n, SeqCst);
            self.0.calls.fetch_add(1, SeqCst);
            thread::sleep(Duration::from_millis(20));
            for (i, b) in out.iter_mut().enumerate() {
                *b = (start + i as u64) as u8
            }
            self.0.active.fetch_sub(1, SeqCst);
            Ok(())
        }
    }
    let stats = Arc::new(Stats::default());
    let tmp = tempfile::tempdir().unwrap();
    let cache = DiskCache::open(tmp.path(), 64).unwrap();
    let opts = Options::new(48, 32, Nz::new(2).unwrap()).with_coalescing(0, 16);
    let sources = ["a", "b"]
        .map(|name| Source::new(Object(stats.clone(), name), cache.clone(), opts.clone()).unwrap());
    for s in &sources {
        s.predict(std::iter::once(0..256)).unwrap()
    }
    let started = SystemTime::now();
    while cache.used() < 64 && started.elapsed().unwrap() < Duration::from_secs(2) {
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(stats.calls.load(SeqCst), 4);
    assert_eq!(stats.peak.load(SeqCst), 2);
    assert_eq!(cache.used(), 64);
    assert!(cache.put(b"pressure", &[0]).is_err());
    for s in sources {
        check(&s, 0, 256);
        assert!(cache.used() <= 64)
    }
}
