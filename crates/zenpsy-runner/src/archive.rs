//! IMI archive discovery and typed, native-endian pixel handoff.
use crate::{cache::Result, range::Source};
use how_far::Pulse;
use imij::{
    Channels, Cicp, ImageInfo, SampleType,
    decode_resources::{DecodePolicy, DecodeSession},
    planes::ReadAt,
};
pub use imij_set::{
    DimensionListing, Entry, EntryMetadata, FilenameListing, Listing, Reader, Summary,
};
use std::{io, ops::Range};
use whereat::prelude::*;
use zenpixels::{
    AlphaMode, ClliCodes, ColorSpace, DiffuseWhite, HdrMetadata, PixelBuf, PixelFormat, Primaries,
    SampleLayout, SignalRange, St2086Codes, Transfer,
    icc::{IccIdentification, IdentificationUse},
};

impl ReadAt for Source {
    fn len(&mut self) -> std::result::Result<u64, imij::Error> {
        Ok(self.size())
    }
    fn read_exact_at(
        &mut self,
        offset: u64,
        out: &mut [u8],
    ) -> std::result::Result<(), imij::Error> {
        self.read(offset, out).map_err(|_| imij::Error::Read)
    }
    fn read_many_at(
        &mut self,
        reqs: &mut [(u64, &mut [u8])],
    ) -> std::result::Result<(), imij::Error> {
        let mut ranges: Vec<_> = reqs
            .iter()
            .map(|(o, b)| *o..o.saturating_add(b.len() as u64))
            .collect();
        ranges.sort_unstable_by_key(|r| r.start);
        self.predict(ranges).map_err(|_| imij::Error::Read)?;
        // Order independent destinations by offset as well, preserving the
        // caller's request array and avoiding backward sequential reads.
        let mut order: Vec<_> = reqs.iter_mut().collect();
        order.sort_unstable_by_key(|r| r.0);
        for (offset, out) in order {
            self.read_exact_at(*offset, out)?
        }
        Ok(())
    }
}

pub fn span(e: &Entry) -> Range<u64> {
    e.offset()..e.offset() + e.len()
}

#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Selector<'a> {
    Key(u64),
    Name(&'a str),
}
/// Refuse ambiguous names, including names repeated in different segments.
pub fn find(reader: &mut Reader<Source>, selector: Selector<'_>) -> Result<Entry> {
    let entry = match selector {
        Selector::Key(k) => reader.get(k).map_err_at(io::Error::other)?,
        Selector::Name(n) => {
            let mut matches = reader.filename_listing(n).map_err_at(io::Error::other)?;
            let e = matches.next(reader).map_err_at(io::Error::other)?;
            if matches.next(reader).map_err_at(io::Error::other)?.is_some() {
                return Err(at!(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "ambiguous filename"
                )));
            }
            e
        }
    };
    entry.ok_or_else(|| {
        at!(io::Error::new(
            io::ErrorKind::NotFound,
            format!("missing archive entry {selector:?}")
        ))
    })
}

/// Match independently indexed archives without fetching the image payloads.
pub fn pair(
    reader: &mut Reader<Source>,
    other: &mut Reader<Source>,
    selector: Selector<'_>,
) -> Result<(Entry, Entry)> {
    Ok((find(reader, selector).at()?, find(other, selector).at()?))
}

fn layout_from_parts(channels: Channels, sample: SampleType) -> Option<SampleLayout> {
    use Channels::*;
    use SampleType::*;
    Some(match (channels, sample) {
        (Rgb, U8) => SampleLayout::RGB8,
        (Rgba, U8) => SampleLayout::RGBA8,
        (Gray, U8) => SampleLayout::GRAY8,
        (GrayAlpha, U8) => SampleLayout::GRAYA8,
        (Rgb, U16) => SampleLayout::RGB16,
        (Rgba, U16) => SampleLayout::RGBA16,
        (Gray, U16) => SampleLayout::GRAY16,
        (GrayAlpha, U16) => SampleLayout::GRAYA16,
        (Rgb, F16) => SampleLayout::RGBF16,
        (Rgba, F16) => SampleLayout::RGBAF16,
        (Gray, F16) => SampleLayout::GRAYF16,
        (GrayAlpha, F16) => SampleLayout::GRAYAF16,
        (Rgb, F32) => SampleLayout::RGBF32,
        (Rgba, F32) => SampleLayout::RGBAF32,
        (Gray, F32) => SampleLayout::GRAYF32,
        (GrayAlpha, F32) => SampleLayout::GRAYAF32,
        _ => return None,
    })
}

fn format_from_parts(
    channels: Channels,
    sample: SampleType,
    cicp: Cicp,
    diffuse_white: Option<DiffuseWhite>,
) -> Option<PixelFormat> {
    if cicp == Cicp::UNSPECIFIED || cicp.matrix_coefficients != 0 {
        return None;
    }
    let layout = layout_from_parts(channels, sample)?;
    let transfer = Transfer::from_cicp(cicp.transfer_characteristics)?;
    let range = if cicp.full_range {
        SignalRange::Full
    } else {
        SignalRange::Narrow
    };
    let alpha = if channels.has_alpha() {
        AlphaMode::Straight
    } else {
        AlphaMode::None
    };
    let cs = match channels {
        Channels::Rgb | Channels::Rgba => {
            let primaries = Primaries::from_cicp(cicp.color_primaries)?;
            ColorSpace::rgb(primaries, transfer, range, alpha, diffuse_white)
        }
        Channels::Gray | Channels::GrayAlpha => {
            ColorSpace::gray(transfer, range, alpha, diffuse_white)
        }
        _ => return None,
    };
    PixelFormat::new(layout, cs).ok()
}

/// Derive a planning [`PixelFormat`] from an archive index [`Summary`] when
/// its CICP code points, channel layout, and sample type are explicitly known.
///
/// Returns `None` when the summary lacks CICP or uses an unsupported layout so
/// callers fall back to probing the entry header instead of guessing sRGB.
pub fn format_from_summary(summary: &Summary) -> Option<PixelFormat> {
    let cicp = summary.cicp?;
    let channels = match summary.channels {
        1 => Channels::Gray,
        2 => Channels::GrayAlpha,
        3 => Channels::Rgb,
        4 => Channels::Rgba,
        _ => return None,
    };
    let sample = match summary.sample {
        0 => SampleType::U8,
        1 => SampleType::U16,
        2 => SampleType::F16,
        5 => SampleType::F32,
        _ => return None,
    };
    format_from_parts(channels, sample, cicp, None)
}

/// Translate only signals whose interpretation is explicitly known on both sides.
///
/// Supports standardized ITU-T H.273 RGB and grayscale CICP spaces (including
/// sRGB, Display P3, BT.2020/BT.2100 PQ and HLG, and linear layouts) in U8,
/// U16, F16 and F32 storage, while refusing unspecified or parametric CICP,
/// non-identity matrices and non-straight alpha.
pub fn format(info: &ImageInfo) -> Result<PixelFormat> {
    let unsupported = || {
        at!(io::Error::new(
            io::ErrorKind::Unsupported,
            "unsupported IMI color, alpha or sample layout"
        ))
    };
    if info.parametric_cicp().is_some()
        || (info.channels().has_alpha() && info.alpha_mode() != imij::AlphaMode::Straight)
    {
        return Err(unsupported());
    }
    format_from_parts(info.channels(), info.sample(), info.cicp(), None).ok_or_else(unsupported)
}

fn icc_matches_format(icc: &[u8], fmt: &PixelFormat) -> bool {
    let Some(id) = IccIdentification::from_icc(icc) else {
        return false;
    };
    if id.valid_use() != IdentificationUse::MatrixTrcSubstitution {
        return false;
    }
    match *fmt.color() {
        ColorSpace::Rgb {
            primaries,
            transfer,
            ..
        } => id.primaries() == primaries && id.transfer() == transfer,
        ColorSpace::Gray { transfer, .. } => id.transfer() == transfer,
        _ => false,
    }
}

/// Decode primary samples with explicit output and working-space ceilings.
/// A summary is advisory, never a substitute for the image's color metadata.
pub fn decode(bytes: &[u8], budget: u64, pulse: &dyn Pulse) -> Result<PixelBuf> {
    let (info, meta) = imij::probe(bytes).map_err(|e| at!(io::Error::other(e)))?;
    if meta.orientation() > 1 || meta.gain_map().is_some() {
        return Err(at!(io::Error::new(
            io::ErrorKind::Unsupported,
            "IMI requires metadata-aware rendering"
        )));
    }
    let mut fmt = format(&info)?;
    if let Some(icc) = meta.icc()
        && !icc_matches_format(icc, &fmt)
    {
        return Err(at!(io::Error::new(
            io::ErrorKind::Unsupported,
            "IMI carries an ICC profile requiring CMS rendering"
        )));
    }
    if let Some(dw) = meta.diffuse_white() {
        let white = DiffuseWhite::new(dw.nits()).ok_or_else(|| {
            at!(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid IMI diffuse white"
            ))
        })?;
        let cs = fmt
            .color()
            .clone()
            .try_with_diffuse_white(white)
            .ok_or_else(|| {
                at!(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "IMI diffuse white incompatible with color space"
                ))
            })?;
        fmt = PixelFormat::new(fmt.layout(), cs).map_err_at(io::Error::other)?;
    }
    let output = info
        .checked_buffer_len()
        .ok_or_else(|| at!(io::Error::from(io::ErrorKind::OutOfMemory)))? as u64;
    let scratch = budget
        .checked_sub(output)
        .ok_or_else(|| at!(io::Error::from(io::ErrorKind::OutOfMemory)))?;
    let mut limits = imij::Limits::DEFAULT;
    limits.max_bytes = output;
    let policy = DecodePolicy::default()
        .with_output_limits(limits)
        .with_max_working_bytes(scratch);
    let (_, pixels) = DecodeSession::with_cancel(policy, || pulse.check().is_err())
        .decode(bytes)
        .map_err(|e| at!(io::Error::other(e)))?;
    let mut buf = PixelBuf::from_bytes(pixels, info.width(), info.height(), fmt)
        .map_err_at(io::Error::other)?;
    let cll = meta
        .content_light_level()
        .map(|b| ClliCodes::from_be_bytes(b).semantic());
    let mdcv = meta
        .mastering_display()
        .map(|b| St2086Codes::from_rgb_order_be_bytes(b).semantic());
    if cll.is_some() || mdcv.is_some() {
        buf = buf.with_hdr(HdrMetadata::new(cll, mdcv));
    }
    Ok(buf)
}
