use super::{Args, Result};
use how_far::NoPulse;
use imij_set::{Entry, Reader};
use std::{
    borrow::Cow,
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{Mutex, PoisonError},
};
use whereat::prelude::*;
use zencodec::{
    ResourceLimits, ThreadingPolicy,
    decode::{DynDecoderConfig, SourceColor},
    estimate::{ComputeEnvironment, ImageCharacteristics},
};
use zenpixels::{
    ColorSpace, HdrMetadata, PixelBuf, PixelFormat, Primaries, SampleLayout, SignalRange, Transfer,
    icc::{IccIdentification, IdentificationUse},
};
use zenpsy_api::FrameSpec;
use zenpsy_runner::{
    archive::{self, Selector},
    cache::DiskCache,
    range::{Http, Local, Options, Source},
};

fn remote(path: &str) -> bool {
    path.starts_with("https://") || path.starts_with("http://")
}
fn ext(path: &str) -> String {
    Path::new(path.split('?').next().unwrap())
        .extension()
        .unwrap_or_default()
        .to_string_lossy()
        .to_lowercase()
}
fn decoder(path: &str) -> Result<Box<dyn DynDecoderConfig>> {
    Ok(match ext(path).as_str() {
        "png" => Box::new(zenpng::PngDecoderConfig::default()),
        "jpg" | "jpeg" => Box::new(zenjpeg::JpegDecoderConfig::default()),
        "webp" => Box::new(zenwebp::zencodec::WebpDecoderConfig::default()),
        _ => return Err(format!("unsupported image {path}").into()),
    })
}

fn probe_layout(info: &zencodec::ImageInfo) -> SampleLayout {
    let high_depth = info.source_color.bit_depth.is_some_and(|b| b > 8);
    let gray = info
        .source_color
        .channel_count
        .is_some_and(|c| c == 1 || c == 2);
    match (gray, info.has_alpha, high_depth) {
        (true, false, false) => SampleLayout::GRAY8,
        (true, true, false) => SampleLayout::GRAYA8,
        (true, false, true) => SampleLayout::GRAY16,
        (true, true, true) => SampleLayout::GRAYA16,
        (false, false, false) => SampleLayout::RGB8,
        (false, true, false) => SampleLayout::RGBA8,
        (false, false, true) => SampleLayout::RGB16,
        (false, true, true) => SampleLayout::RGBA16,
    }
}

fn resolve_local_format(layout: SampleLayout, sc: &SourceColor) -> Result<PixelFormat> {
    let fmt = zencodec::helpers::pixel_format_for_decoded_pixels(layout, sc, None)
        .map_err(|e| format!("unsupported color metadata: {e}"))?;
    match fmt.color() {
        ColorSpace::Icc { profile, alpha, .. } => {
            let Some(id) = IccIdentification::from_icc(profile) else {
                return Err(
                    "unrecognized ICC profile requires a CMS backend before scoring".into(),
                );
            };
            if id.valid_use() != IdentificationUse::MatrixTrcSubstitution {
                return Err(
                    "ICC profile requires a full CMS transform (not matrix+TRC substitutable)"
                        .into(),
                );
            }
            let cs = if layout.order().is_gray_family() {
                ColorSpace::gray(id.transfer(), SignalRange::Full, *alpha, sc.diffuse_white)
            } else {
                ColorSpace::rgb(
                    id.primaries(),
                    id.transfer(),
                    SignalRange::Full,
                    *alpha,
                    sc.diffuse_white,
                )
            };
            Ok(PixelFormat::new(layout, cs)?)
        }
        ColorSpace::Rgb {
            primaries: Primaries::Unknown,
            ..
        }
        | ColorSpace::Rgb {
            transfer: Transfer::Unknown,
            ..
        }
        | ColorSpace::Gray {
            transfer: Transfer::Unknown,
            ..
        } => Err("unknown color primaries or transfer cannot be scored safely".into()),
        _ => Ok(fmt),
    }
}

fn local_hdr_metadata(sc: &SourceColor) -> Option<HdrMetadata> {
    if sc.content_light_level.is_some() || sc.mastering_display.is_some() {
        Some(HdrMetadata::new(
            sc.content_light_level,
            sc.mastering_display,
        ))
    } else {
        None
    }
}

fn apply_imij_metadata(mut fmt: PixelFormat, meta: &imij::Metadata) -> Result<(PixelFormat, bool)> {
    if let Some(dw) = meta.diffuse_white() {
        let white = zenpixels::DiffuseWhite::new(dw.nits()).ok_or("invalid IMI diffuse white")?;
        let cs = fmt
            .color()
            .clone()
            .try_with_diffuse_white(white)
            .ok_or("IMI diffuse white incompatible with color space")?;
        fmt = PixelFormat::new(fmt.layout(), cs)?;
    }
    let has_hdr = meta.content_light_level().is_some() || meta.mastering_display().is_some();
    Ok((fmt, has_hdr))
}

pub struct Set {
    source: Source,
    reader: Mutex<Reader<Source>>,
}
impl Set {
    fn open(path: &str, cache: DiskCache, options: Options) -> Result<Self> {
        let source = if remote(path) {
            Source::new(Http::open(path)?, cache, options)?
        } else {
            Source::new(Local::open(path)?, cache, options)?
        };
        let reader = Mutex::new(Reader::open(source.clone())?);
        Ok(Self { source, reader })
    }
    fn reader(&self) -> std::sync::MutexGuard<'_, Reader<Source>> {
        self.reader.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

pub struct Item<'a> {
    name: String,
    pub spec: FrameSpec,
    entry: Option<(&'a Set, Entry)>,
    len: u64,
    decode_bytes: u64,
}

impl Item<'_> {
    /// Keep local file labels consistent across directory scans and manifests.
    pub fn label(&self) -> String {
        if cfg!(windows) && self.entry.is_none() && !self.name.starts_with(r"\\?\") {
            self.name.replace('\\', "/")
        } else {
            self.name.clone()
        }
    }

    pub fn reserve(&self) -> u64 {
        self.len
            .saturating_add(self.decode_bytes)
            .saturating_add(self.spec.pixels().unwrap().saturating_mul(12))
    }
    pub fn decode(&self) -> Result<PixelBuf> {
        let frame = if let Some((set, e)) = &self.entry {
            let bytes = set.reader().read_entry_bounded(e, self.len.try_into()?)?;
            archive::decode(&bytes, self.decode_bytes, &NoPulse)?
        } else {
            let data = read(&self.name, self.len)?;
            if matches!(ext(&self.name).as_str(), "imij" | "imi") {
                archive::decode(&data, self.decode_bytes, &NoPulse)?
            } else {
                let decoder = decoder(&self.name)?;
                let mut job = decoder.dyn_job();
                job.set_limits(
                    ResourceLimits::none()
                        .with_max_memory(self.decode_bytes)
                        .with_max_pixels(self.spec.pixels().unwrap())
                        .with_threading(ThreadingPolicy::Sequential),
                );
                let output = job.into_decoder(Cow::Owned(data), &[])?.decode()?;
                let sc = output.info().source_color.clone();
                let mut frame = output.into_buffer();
                let fmt = resolve_local_format(frame.format().layout(), &sc)?;
                if frame.format() != &fmt {
                    frame = frame.with_format(fmt)?;
                }
                if let Some(hdr) = local_hdr_metadata(&sc) {
                    frame = frame.with_hdr(hdr);
                }
                frame
            }
        };
        if (frame.width(), frame.height()) != self.spec.size() {
            return Err("image dimensions disagree with index".into());
        }
        Ok(frame)
    }
}

fn read(path: &str, len: u64) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut file = fs::File::open(path)?;
    if file.metadata()?.len() != len {
        return Err("image changed after planning".into());
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len.try_into()?)?;
    bytes.resize(len.try_into()?, 0);
    file.read_exact(&mut bytes)?;
    Ok(bytes)
}

pub struct Inputs {
    pub groups: BTreeMap<String, Vec<String>>,
    pub window: u64,
    sets: BTreeMap<String, Set>,
    ram: u64,
}
impl Inputs {
    pub fn item(&self, name: &str) -> Result<Item<'_>> {
        let mut entry = None;
        let mut estimate = 0;
        let mut has_hdr = false;
        let (w, h, fmt, len) = if let Some((path, id)) = name.split_once('#') {
            let set = &self.sets[path];
            let selector = if let Some(n) = id.strip_prefix("name:") {
                Selector::Name(n)
            } else if let Ok(k) = id.parse() {
                Selector::Key(k)
            } else {
                Selector::Name(id)
            };
            let e = archive::find(&mut set.reader(), selector).at_crate(crate::at_crate_info())?;
            let s = e.summary();
            let mut dims = (s.width, s.height);
            let len = e.len();
            let summary_fmt = (dims.0 != 0 && dims.1 != 0)
                .then(|| archive::format_from_summary(&s))
                .flatten();
            // Plain non-linear SDR entries can be planned directly from the index
            // summary without fetching image bytes. HDR (PQ/HLG) and linear
            // entries may carry `cLLI`/`mDCV`/`dWHI` chunks that alter planning,
            // so probe them when they fit within `--max-ram`.
            let needs_probe = match &summary_fmt {
                Some(f) => f.color().is_hdr() || f.color().transfer() == Some(Transfer::Linear),
                None => true,
            };
            let fmt = if !needs_probe {
                summary_fmt.unwrap()
            } else if len <= self.ram
                && let Ok(limit) = usize::try_from(len)
            {
                let bytes = set.reader().read_entry_bounded(&e, limit)?;
                let (info, meta) = imij::probe(&bytes)?;
                dims = (info.width(), info.height());
                let (probed_fmt, probed_hdr) = apply_imij_metadata(archive::format(&info)?, &meta)?;
                has_hdr = probed_hdr;
                probed_fmt
            } else if let Some(f) = summary_fmt {
                f
            } else {
                let mut reader = set.reader();
                let image = imij::region::RegionReader::open(reader.entry_source(&e)?)?;
                let info = image.info();
                dims = (info.width(), info.height());
                archive::format(info)?
            };
            entry = Some((set, e));
            (dims.0, dims.1, fmt, len)
        } else {
            let len = fs::metadata(name)?.len();
            if len > self.ram {
                return Err("encoded file exceeds --max-ram".into());
            }
            let bytes = read(name, len)?;
            if matches!(ext(name).as_str(), "imij" | "imi") {
                let (i, meta) = imij::probe(&bytes)?;
                let (fmt, probed_hdr) = apply_imij_metadata(archive::format(&i)?, &meta)?;
                has_hdr = probed_hdr;
                (i.width(), i.height(), fmt, len)
            } else {
                let config = decoder(name)?;
                let i = config.dyn_job().probe(&bytes)?;
                let layout = probe_layout(&i);
                let fmt = resolve_local_format(layout, &i.source_color)?;
                has_hdr = local_hdr_metadata(&i.source_color).is_some();
                let image = ImageCharacteristics::new(i.width, i.height, fmt.clone());
                let est = config.estimate_decode_resources(
                    &image,
                    &ComputeEnvironment::conservative().with_cores(1),
                );
                estimate = est
                    .peak_memory_bytes_max()
                    .or(est.peak_memory_bytes_est())
                    .unwrap_or(0);
                (i.width, i.height, fmt, len)
            }
        };
        let spec = FrameSpec::packed(w, h, fmt).with_hdr(has_hdr);
        let decode_bytes = estimate.max(
            spec.pixels()
                .unwrap()
                .saturating_mul(32)
                .saturating_add(2 << 20),
        );
        Ok(Item {
            name: name.to_owned(),
            spec,
            entry,
            len,
            decode_bytes,
        })
    }

    pub fn schedule(&self, items: &[Item<'_>], dry: bool) -> Result<String> {
        let mut plan = Vec::new();
        for (name, set) in &self.sets {
            let spans = items.iter().filter_map(|item| {
                item.entry
                    .as_ref()
                    .filter(|(s, _)| std::ptr::eq(*s, set))
                    .map(|(_, e)| archive::span(e))
            });
            if dry {
                for r in set.source.schedule(spans)? {
                    plan.push(format!("{name}@{}+{}", r.start, r.end - r.start));
                }
            } else {
                set.source.predict(spans)?
            }
        }
        Ok(plan.join(" "))
    }
}

fn images(dir: &Path) -> Result<Vec<String>> {
    let mut files = Vec::new();
    for file in fs::read_dir(dir)? {
        let path = file?.path();
        let name = path.to_str().ok_or("non-UTF8 image path")?;
        if path.is_file()
            && matches!(
                ext(name).as_str(),
                "jpg" | "jpeg" | "png" | "webp" | "imi" | "imij"
            )
        {
            files.push(name.to_owned())
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(format!("no images in {}", dir.display()).into());
    }
    Ok(files)
}

pub fn collect(args: &Args, ram: u64) -> Result<Inputs> {
    let mut groups = BTreeMap::<String, Vec<String>>::new();
    let mut add = |r: String, c: String| groups.entry(r).or_default().push(c);
    let mut paths = args.inputs.clone();
    let mut auto = false;
    let single_set = paths.len() == 1 && ext(&paths[0]) == "imijset";
    if !single_set && !(args.key.is_empty() && args.filename.is_empty() && args.pair.is_empty()) {
        return Err("--key, --filename and --pair require one archive".into());
    }
    if let Some(path) = &args.manifest {
        if !paths.is_empty() {
            return Err("manifest takes the place of positional inputs".into());
        }
        let resolve = |s: &str| -> String {
            if remote(s) {
                s.to_owned()
            } else {
                path.parent()
                    .unwrap_or(Path::new("."))
                    .join(s)
                    .to_string_lossy()
                    .into_owned()
            }
        };
        let mut csv = csv::ReaderBuilder::new()
            .has_headers(false)
            .from_path(path)?;
        for (i, row) in csv.records().enumerate() {
            let row = row?;
            if row.len() != 2 {
                return Err("manifest expects reference,candidate".into());
            }
            if i == 0 && &row[0] == "reference" && &row[1] == "candidate" {
                continue;
            }
            add(resolve(&row[0]), resolve(&row[1]));
        }
    } else if single_set {
        let set = &paths[0];
        let mut ids = args
            .key
            .iter()
            .map(ToString::to_string)
            .chain(args.filename.iter().map(|n| format!("name:{n}")));
        if let Some(r) = ids.next() {
            let candidates: Vec<_> = ids.collect();
            if candidates.is_empty() {
                return Err("select at least two archive entries".into());
            }
            for c in candidates {
                add(format!("{set}#{r}"), format!("{set}#{c}"))
            }
        }
        for pair in &args.pair {
            let (r, c) = pair.split_once('=').ok_or("--pair requires REF=CAND")?;
            add(format!("{set}#{r}"), format!("{set}#{c}"));
        }
    } else if paths.len() == 2
        && paths
            .iter()
            .all(|p| !p.contains('#') && ext(p) == "imijset")
    {
        auto = true
    } else if paths.len() == 2 && paths.iter().all(|p| Path::new(p).is_dir()) {
        for r in images(Path::new(&paths[0]))? {
            let c = Path::new(&paths[1]).join(Path::new(&r).file_name().unwrap());
            add(r, c.to_string_lossy().into_owned())
        }
    } else if paths.len() >= 2 {
        let r = paths.remove(0);
        for c in &paths {
            if Path::new(c).is_dir() {
                for file in images(Path::new(c))? {
                    add(r.clone(), file)
                }
            } else {
                add(r.clone(), c.clone())
            }
        }
    }
    let archives: std::collections::BTreeSet<_> = if auto {
        paths.iter().cloned().collect()
    } else {
        groups
            .iter()
            .flat_map(|(r, cs)| std::iter::once(r).chain(cs))
            .filter_map(|s| s.split_once('#').map(|(path, _)| path.to_owned()))
            .collect()
    };
    let mut sets = BTreeMap::new();
    let mut window = 0;
    if !archives.is_empty() {
        let dir = args.cache_dir.clone().unwrap_or_else(|| {
            std::env::var_os("XDG_CACHE_HOME")
                .map(PathBuf::from)
                .or_else(|| std::env::var_os("HOME").map(|p| PathBuf::from(p).join(".cache")))
                .unwrap_or_else(std::env::temp_dir)
                .join("zenpsy")
        });
        let cache = DiskCache::open(dir, args.max_diskcache_quota)?;
        let n = archives.len() as u64;
        // Reader retains a 64 KiB tail and up to 1 MiB of encoded index pages.
        let metadata = n.saturating_mul((1 << 20) + 65536);
        let available = ram
            .checked_sub(metadata)
            .ok_or("archive index exceeds --max-ram")?;
        let mut payload = args.prefetch_bytes.max(65536).min(available / 4);
        if args.max_diskcache_quota != 0 {
            payload = payload.min(args.max_diskcache_quota.max(n))
        }
        window = metadata + payload;
        let opts = Options::new(
            args.prefetch_bytes.min(args.max_diskcache_quota) / n,
            payload / n,
            args.http_concurrency,
        );
        for path in archives {
            sets.insert(path.clone(), Set::open(&path, cache.clone(), opts.clone())?);
        }
    }
    if auto {
        let mut reader = sets[&paths[0]].reader();
        let mut listing = reader.listing()?;
        while let Some(e) = listing.next(&mut reader)? {
            let id = if args.match_by == "filename" {
                format!("name:{}", e.metadata().filename().ok_or("unnamed entry")?)
            } else {
                e.key().to_string()
            };
            groups
                .entry(format!("{}#{id}", paths[0]))
                .or_default()
                .push(format!("{}#{id}", paths[1]));
        }
    }
    if groups.is_empty() {
        return Err("no pairs selected (try --help)".into());
    }
    Ok(Inputs {
        groups,
        sets,
        window,
        ram,
    })
}
