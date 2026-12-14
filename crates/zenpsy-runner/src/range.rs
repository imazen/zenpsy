//! Ordered lookahead for immutable byte objects. A window is shared by all
//! clones, including the handle owned by an archive reader.
use crate::cache::{DiskCache, Pin, Result, buffer};
pub use crate::transport::{Http, Local, RangeTransport};
use how_far::{NoPulse, Pulse};
use std::{
    collections::VecDeque,
    io,
    num::NonZeroUsize,
    ops::Range,
    sync::{Arc, Condvar, Mutex, PoisonError},
    thread::{self, JoinHandle},
};
use whereat::prelude::*;

/// Cloned options share a transport concurrency ceiling across objects.
/// Byte windows are per source.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Options {
    bytes: u64,
    ram: u64,
    concurrency: usize,
    slots: Arc<Slots>,
    gap: u64,
    chunk: u64,
}
#[derive(Debug)]
struct Slots(Mutex<usize>, Condvar);

struct Permit<'a>(&'a Slots);

impl Slots {
    fn acquire(&self) -> Permit<'_> {
        let free = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let mut free = self
            .1
            .wait_while(free, |n| *n == 0)
            .unwrap_or_else(PoisonError::into_inner);
        *free -= 1;
        Permit(self)
    }
}
impl Drop for Permit<'_> {
    fn drop(&mut self) {
        let slots = self.0;
        *slots.0.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        slots.1.notify_one();
    }
}

impl Options {
    pub fn new(prefetch_bytes: u64, ram_bytes: u64, http_concurrency: NonZeroUsize) -> Self {
        Self {
            bytes: prefetch_bytes,
            ram: ram_bytes,
            concurrency: http_concurrency.get(),
            slots: Arc::new(Slots(Mutex::new(http_concurrency.get()), Condvar::new())),
            gap: 4096,
            chunk: 1 << 20,
        }
    }
    pub fn with_coalescing(mut self, gap: u64, chunk: u64) -> Self {
        self.gap = gap;
        self.chunk = chunk;
        self
    }
}

fn bad() -> At<io::Error> {
    at!(io::Error::new(
        io::ErrorKind::InvalidInput,
        "invalid range or zero RAM/chunk budget"
    ))
}

struct Page {
    data: Vec<u8>,
    _pin: Option<Pin>,
}
struct Job {
    span: Range<u64>,
    worker: Option<JoinHandle<Result<Page>>>,
    page: Option<Page>,
}
fn check(pulse: &dyn Pulse) -> Result<()> {
    pulse
        .check()
        .map_err(|r| at!(io::Error::new(io::ErrorKind::Interrupted, r.to_string())))
}

impl Job {
    fn wait(&self, pulse: &dyn Pulse) -> Result<()> {
        if pulse.may_stop() {
            while self.worker.as_ref().is_some_and(|w| !w.is_finished()) {
                check(pulse)?;
                thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        check(pulse)
    }
    fn join(&mut self, pulse: &dyn Pulse) -> Result<&Page> {
        self.wait(pulse)?;
        if let Some(w) = self.worker.take() {
            self.page = Some(
                w.join()
                    .map_err(|_| at!(io::Error::other("fetch worker panicked")))??,
            );
        }
        self.page
            .as_ref()
            .ok_or_else(|| at!(io::Error::other("fetch failed")))
    }
}
impl Drop for Job {
    fn drop(&mut self) {
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

struct Pipeline {
    transport: Arc<dyn RangeTransport>,
    cache: DiskCache,
    opts: Options,
    queue: VecDeque<Range<u64>>,
    jobs: Vec<Job>,
}

impl Pipeline {
    fn window(&self) -> u64 {
        self.jobs.iter().map(|j| j.span.end - j.span.start).sum()
    }
    fn schedule(
        &self,
        ranges: impl IntoIterator<Item = Range<u64>>,
    ) -> Result<VecDeque<Range<u64>>> {
        let mut q: VecDeque<Range<u64>> = VecDeque::new();
        for r in ranges {
            if r.start > r.end || r.end > self.transport.size() {
                return Err(bad());
            }
            if let Some(prev) = q.back_mut()
                && r.start >= prev.start
                && r.start <= prev.end.saturating_add(self.opts.gap)
                && r.end - prev.start <= self.opts.chunk
            {
                prev.end = prev.end.max(r.end);
                continue;
            }
            if !r.is_empty() {
                q.try_reserve(1).map_err(|e| at!(io::Error::other(e)))?;
                q.push_back(r);
            }
        }
        Ok(q)
    }

    fn start(&mut self, span: Range<u64>) -> Result<()> {
        let (t, cache) = (self.transport.clone(), self.cache.clone());
        let (offset, len) = (span.start, span.end - span.start);
        let key = format!("{}@{offset}+{len}", t.identity());
        let pin = cache.pin(key.as_bytes());
        let slots = self.opts.slots.clone();
        let worker = thread::Builder::new()
            .spawn(move || {
                let mut data = buffer(len)?;
                if let Some(p) = pin {
                    match p.read_into(&mut data) {
                        Ok(()) => {
                            return Ok(Page {
                                data,
                                _pin: Some(p),
                            });
                        }
                        Err(e) if e.error().kind() == io::ErrorKind::InvalidData => drop(p),
                        Err(e) => return Err(e),
                    }
                }
                {
                    let _permit = slots.acquire();
                    t.read(offset, &mut data).map_err(whereat::at)?;
                }
                let pin = if cache.max_diskcache_quota() == 0 {
                    None
                } else {
                    match cache.put(key.as_bytes(), &data) {
                        Ok(p) => Some(p),
                        Err(e) if e.error().kind() == io::ErrorKind::WouldBlock => None,
                        Err(e) => return Err(e),
                    }
                };
                Ok(Page { data, _pin: pin })
            })
            .map_err(whereat::at)?;
        self.jobs.push(Job {
            span,
            worker: Some(worker),
            page: None,
        });
        Ok(())
    }
    fn fill(&mut self) -> Result<()> {
        while self.jobs.len() < self.opts.concurrency {
            let remaining = self.opts.bytes.saturating_sub(self.window());
            let Some(next) = self.queue.front_mut() else {
                break;
            };
            let end = next.end.min(next.start.saturating_add(self.opts.chunk));
            let span = next.start..end;
            if end - span.start > remaining {
                break;
            }
            next.start = end;
            if next.is_empty() {
                self.queue.pop_front();
            }
            self.start(span)?;
        }
        Ok(())
    }
    fn read(&mut self, mut offset: u64, mut out: &mut [u8], pulse: &dyn Pulse) -> Result<()> {
        let end = offset
            .checked_add(out.len() as u64)
            .filter(|&n| n <= self.transport.size())
            .ok_or_else(bad)?;
        while !out.is_empty() {
            check(pulse)?;
            let i = if let Some(i) = self.jobs.iter().position(|j| j.span.contains(&offset)) {
                i
            } else {
                let limit = end.min(offset.saturating_add(self.opts.chunk));
                while self.jobs.len() >= self.opts.concurrency
                    || limit - offset > self.opts.ram - self.window()
                {
                    self.jobs.last().unwrap().wait(pulse)?;
                    self.jobs.pop();
                }
                self.start(offset..limit)?;
                self.jobs.len() - 1
            };
            let job = &mut self.jobs[i];
            let take = end.min(job.span.end) - offset;
            let at = (offset - job.span.start) as usize;
            let n = take as usize;
            let finished = offset + take == job.span.end;
            let page = job.join(pulse)?;
            out[..n].copy_from_slice(&page.data[at..at + n]);
            out = &mut out[n..];
            offset += take;
            if finished {
                self.jobs.remove(i);
            }
            self.fill()?;
        }
        Ok(())
    }
}

#[derive(Clone)]
pub struct Source(Arc<Mutex<Pipeline>>);
impl Source {
    pub fn new(
        transport: impl RangeTransport,
        cache: DiskCache,
        mut opts: Options,
    ) -> Result<Self> {
        let quota = cache.max_diskcache_quota();
        if quota > 0 {
            opts.ram = opts.ram.min(quota)
        }
        opts.bytes = opts.bytes.min(opts.ram).min(quota);
        opts.chunk = opts.chunk.min(opts.ram);
        if opts.bytes > 0 {
            opts.chunk = opts.chunk.min(opts.bytes)
        }
        if opts.chunk == 0 {
            return Err(bad());
        }
        if transport.sequential() {
            opts.concurrency = 1
        }
        Ok(Self(Arc::new(Mutex::new(Pipeline {
            transport: Arc::new(transport),
            cache,
            opts,
            queue: VecDeque::new(),
            jobs: Vec::new(),
        }))))
    }
    fn pipeline(&self) -> std::sync::MutexGuard<'_, Pipeline> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
    pub fn size(&self) -> u64 {
        self.pipeline().transport.size()
    }
    /// Inspect coalesced fetch spans in execution order. For very large
    /// objects use `predict` directly to split requests lazily.
    pub fn schedule(
        &self,
        ranges: impl IntoIterator<Item = Range<u64>>,
    ) -> Result<Vec<Range<u64>>> {
        let p = self.pipeline();
        let mut spans = Vec::new();
        if p.opts.bytes == 0 {
            return Ok(spans);
        }
        for mut r in p.schedule(ranges)? {
            let count =
                usize::try_from((r.end - r.start).div_ceil(p.opts.chunk)).map_err(|_| bad())?;
            spans
                .try_reserve(count)
                .map_err(|e| at!(io::Error::other(e)))?;
            while !r.is_empty() {
                let end = r.end.min(r.start.saturating_add(p.opts.chunk));
                spans.push(r.start..end);
                r.start = end;
            }
        }
        Ok(spans)
    }
    /// Replace the lookahead order and start the first bounded window.
    pub fn predict(&self, ranges: impl IntoIterator<Item = Range<u64>>) -> Result<()> {
        let mut p = self.pipeline();
        let q = p.schedule(ranges)?;
        p.jobs.clear();
        p.queue = q;
        p.fill()
    }
    pub fn read(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        self.read_with_pulse(offset, out, &NoPulse)
    }
    /// Cancellation interrupts a wait without detaching any I/O. The source
    /// owns outstanding requests until their next use or final drop.
    pub fn read_with_pulse(&self, offset: u64, out: &mut [u8], pulse: &dyn Pulse) -> Result<()> {
        let mut p = loop {
            check(pulse)?;
            match self.0.try_lock() {
                Ok(p) => break p,
                Err(std::sync::TryLockError::Poisoned(e)) => break e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    thread::sleep(std::time::Duration::from_millis(2))
                }
            }
        };
        p.read(offset, out, pulse).at()
    }
}
