//! Compare full-reference images or archive entries.
#![forbid(unsafe_code)]
mod input;

use clap::Parser;
use how_far::NoPulse;
use serde::Serialize;
use std::{
    fs,
    io::{self, Write},
    num::NonZeroUsize,
    path::PathBuf,
    sync::{Mutex, PoisonError},
};
use whereat::prelude::*;
use zenpsy_api::{ErrorKind, MapView, MetricError, MetricResult};
use zenpsy_runner::{Backend, Frame, ResourceBudget, Runner};

whereat::define_at_crate_info!(path = "crates/zenpsy-cli/");
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn bytes(value: &str) -> std::result::Result<u64, String> {
    let s = value.trim().to_ascii_lowercase();
    let (digits, unit) = s.split_at(s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len()));
    let factor = match unit.trim() {
        "" | "b" => 1,
        "k" | "kib" => 1 << 10,
        "m" | "mib" => 1 << 20,
        "g" | "gib" => 1 << 30,
        "kb" => 1000,
        "mb" => 1_000_000,
        "gb" => 1_000_000_000,
        _ => return Err("use B, KiB, MiB or GiB".into()),
    };
    digits
        .parse::<u64>()
        .ok()
        .and_then(|v| v.checked_mul(factor))
        .ok_or_else(|| format!("invalid byte count {value}"))
}

#[derive(Parser)]
#[command(
    about = "Compare images with perceptual metrics",
    after_help = "Examples\n  zenpsy original.png a.jpg b.webp\n  zenpsy photos.imijset --pair 1=2 --pair 1=3 --plan\n  zenpsy a.imijset b.imijset --match-by filename"
)]
struct Args {
    /// Reference and candidates, two directories or sets, or a single set
    #[arg(value_name = "INPUT")]
    inputs: Vec<String>,
    /// CSV with reference,candidate paths relative to the manifest
    #[arg(long)]
    manifest: Option<PathBuf>,
    /// Archive keys in reference-first order
    #[arg(long, value_delimiter = ',')]
    key: Vec<u64>,
    /// Exact archive filenames in reference-first order
    #[arg(long)]
    filename: Vec<String>,
    /// Archive pair REF=CAND using keys or names (repeatable)
    #[arg(long)]
    pair: Vec<String>,
    #[arg(long,default_value="key",value_parser=["key","filename"])]
    match_by: String,
    /// Host budget in bytes or KiB, MiB, GiB
    #[arg(long,value_parser=bytes)]
    max_ram: Option<u64>,
    /// Total compute threads across candidate lanes
    #[arg(long)]
    max_threads: Option<NonZeroUsize>,
    /// Hard disk cache payload limit, zero for demand-only streaming
    #[arg(long,default_value="1GiB",value_parser=bytes)]
    max_diskcache_quota: u64,
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    /// Combined lookahead payload across archives
    #[arg(long,default_value="16MiB",value_parser=bytes)]
    prefetch_bytes: u64,
    #[arg(long, default_value = "4")]
    http_concurrency: NonZeroUsize,
    /// Comma-separated list of fast-ssim2, butteraugli, zensim
    #[arg(long, value_delimiter = ',')]
    metrics: Vec<String>,
    /// Probe headers and show resource and range plans without decoding
    #[arg(long)]
    plan: bool,
    #[arg(long,default_value="table",value_parser=["table","json","csv"])]
    format: String,
    /// Write primary native maps as little-endian row-major f32
    #[arg(long)]
    maps: bool,
    #[arg(long, default_value = "maps")]
    map_dir: PathBuf,
    #[arg(long,value_parser=bytes,default_value="64MiB")]
    max_map_bytes: u64,
}

#[derive(Serialize)]
struct Row {
    reference: String,
    candidate: String,
    metric: String,
    score: Option<f64>,
    map: Option<String>,
    host_bytes: u64,
    lanes: usize,
    threads_per_lane: usize,
    prefetch: String,
}

fn runner(args: &Args, budget: ResourceBudget) -> Result<Runner<'static>> {
    let mut r = Runner::new(budget).with_maps(args.maps);
    if args.metrics.is_empty() {
        return Err("no enabled metrics".into());
    }
    for name in &args.metrics {
        r = r.with_metric(metric(name)?, vec![]);
    }
    Ok(r)
}

fn metric(name: &str) -> Result<Backend<'static>> {
    match name {
        #[cfg(feature = "fast-ssim2")]
        "fast-ssim2" | "ssimulacra2" => Ok(Backend::Warm(Box::new(zenpsy_api::Erased::new(
            fast_ssim2::zenpsy::Ssimulacra2,
        )))),
        #[cfg(feature = "butteraugli")]
        "butteraugli" => Ok(Backend::Warm(Box::new(zenpsy_api::Erased::new(
            butteraugli::ButteraugliMetric::new(),
        )))),
        #[cfg(feature = "zensim")]
        "zensim" => Ok(Backend::Warm(Box::new(zenpsy_api::Erased::new(
            zensim::zenpsy::ZenpsyMetric::new(zensim::ZensimProfile::A),
        )))),
        _ => Err(format!("unknown or disabled metric {name}").into()),
    }
}

fn write_map(args: &Args, id: usize, map: MapView<'_>, remaining: &mut u64) -> io::Result<String> {
    let bytes = u64::from(map.width()) * u64::from(map.height());
    *remaining = remaining
        .checked_sub(bytes.saturating_mul(4))
        .ok_or_else(|| io::Error::other("map budget exceeded"))?;
    fs::create_dir_all(&args.map_dir)?;
    let path = args
        .map_dir
        .join(format!("{id}-{}x{}.f32", map.width(), map.height()));
    let mut file = io::BufWriter::new(fs::File::create_new(&path)?);
    for y in 0..map.height() {
        for sample in map
            .f32_row(y)
            .ok_or_else(|| io::Error::other("expected f32 map"))?
        {
            file.write_all(&sample.to_le_bytes())?;
        }
    }
    file.flush()?;
    Ok(path.display().to_string())
}

fn execute(args: &Args) -> Result<Vec<Row>> {
    let host = ResourceBudget::probe();
    let budget = ResourceBudget::new(
        args.max_ram.unwrap_or(host.host_bytes()),
        0,
        args.max_threads.unwrap_or(host.max_threads()),
    );
    let mut runner = runner(args, budget)?;
    let inputs = input::collect(args, budget.host_bytes())?;
    let mut rows = Vec::new();
    let remaining = Mutex::new(args.max_map_bytes);
    for (reference, candidates) in &inputs.groups {
        let items: Vec<_> = std::iter::once(reference)
            .chain(candidates)
            .map(|p| inputs.item(p))
            .collect::<Result<_>>()?;
        let r = &items[0];
        let cs = &items[1..];
        if cs.iter().any(|c| c.spec.size() != r.spec.size()) {
            return Err(format!("dimension mismatch for {reference}").into());
        }
        let fixed = r
            .reserve()
            .checked_add(inputs.window)
            .ok_or("size overflow")?;
        runner = runner.with_reservation(fixed, cs.iter().map(input::Item::reserve).max().unwrap());
        let plan = runner.plan(&r.spec, cs.len()).at()?;
        let prefetch = inputs.schedule(&items, args.plan)?;
        let index = rows.len();
        for c in cs {
            for metric in &args.metrics {
                rows.push(Row {
                    reference: r.name.clone(),
                    candidate: c.name.clone(),
                    metric: metric.clone(),
                    score: None,
                    map: None,
                    host_bytes: plan.host_bytes(),
                    lanes: plan.lanes(),
                    threads_per_lane: plan.threads_per_lane().get(),
                    prefetch: String::new(),
                });
            }
        }
        rows[index].prefetch = prefetch;
        if args.plan {
            continue;
        }
        let frame = r.decode()?;
        let rows = Mutex::new(&mut rows[index..]);
        let emit = |i: usize, k: usize, out: &zenpsy_api::EvaluationRef<'_>| -> MetricResult<()> {
            let offset = i * args.metrics.len() + k;
            let mut rows = rows.lock().unwrap_or_else(PoisonError::into_inner);
            let row = &mut rows[offset];
            row.score = Some(
                out.primary_score()
                    .ok_or_else(|| at!(MetricError::new(ErrorKind::Internal)))?
                    .value,
            );
            if args.maps {
                let map = out
                    .primary_map()
                    .ok_or_else(|| at!(MetricError::new(ErrorKind::NoMap)))?;
                row.map = Some(
                    write_map(
                        args,
                        index + offset,
                        map,
                        &mut remaining.lock().unwrap_or_else(PoisonError::into_inner),
                    )
                    .map_err(|e| at!(MetricError::from_detail(ErrorKind::Resource, e)))?,
                );
            }
            Ok(())
        };
        let actual = runner
            .run(
                &frame.view(),
                cs.len(),
                |i| {
                    cs[i].decode().map_err(|e| {
                        at!(MetricError::new(ErrorKind::InvalidInput).with_boxed_detail(e))
                    })
                },
                &NoPulse,
                &emit,
            )
            .at()?;
        for row in rows.into_inner().unwrap_or_else(PoisonError::into_inner) {
            row.host_bytes = actual.host_bytes();
            row.lanes = actual.lanes();
            row.threads_per_lane = actual.threads_per_lane().get();
        }
    }
    Ok(rows)
}

fn main() -> Result<()> {
    let mut args = Args::parse();
    if args.metrics.is_empty() {
        if cfg!(feature = "fast-ssim2") {
            args.metrics.push("fast-ssim2".into())
        }
        if cfg!(feature = "butteraugli") {
            args.metrics.push("butteraugli".into())
        }
        if cfg!(feature = "zensim") && args.metrics.is_empty() {
            args.metrics.push("zensim".into())
        }
    }
    let rows = execute(&args)?;
    let mut stdout = io::stdout().lock();
    match args.format.as_str() {
        "json" => {
            serde_json::to_writer(&mut stdout, &rows)?;
            writeln!(stdout)?
        }
        "csv" => {
            let mut writer = csv::Writer::from_writer(stdout);
            for r in rows {
                writer.serialize(r)?
            }
            writer.flush()?;
        }
        _ => {
            for r in rows {
                writeln!(
                    stdout,
                    "{} -> {}  {}  {}",
                    r.reference,
                    r.candidate,
                    r.metric,
                    r.score.map(|v| v.to_string()).unwrap_or_else(|| format!(
                        "{} bytes, {} lanes, {} threads/lane",
                        r.host_bytes, r.lanes, r.threads_per_lane
                    ))
                )?;
                if !r.prefetch.is_empty() {
                    writeln!(stdout, "  prefetch {}", r.prefetch)?
                }
                if let Some(path) = r.map {
                    writeln!(stdout, "  map {path}")?
                }
            }
        }
    }
    Ok(())
}
