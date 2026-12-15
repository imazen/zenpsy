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
use zenpixels::{PixelBuf, PixelFormat};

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
        Selector::Key(k) => reader.get(k).map_err(whereat::at)?,
        Selector::Name(n) => {
            let mut matches = reader.filename_listing(n).map_err(whereat::at)?;
            let e = matches.next(reader).map_err(whereat::at)?;
            if matches.next(reader).map_err(whereat::at)?.is_some() {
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

/// Translate only signals whose interpretation is known on both sides.
pub fn format(info: &ImageInfo) -> Result<PixelFormat> {
    let unsupported = || {
        at!(io::Error::new(
            io::ErrorKind::Unsupported,
            "unsupported IMI color, alpha or sample layout"
        ))
    };
    if info.parametric_cicp().is_some()
        || (info.channels.has_alpha() && info.alpha_mode != imij::AlphaMode::Straight)
    {
        return Err(unsupported());
    }
    let linear = Cicp {
        transfer_characteristics: 8,
        ..Cicp::SRGB
    };
    use Channels::*;
    use SampleType::*;
    Ok(match (info.channels, info.sample, info.cicp) {
        (Rgb, U8, Cicp::SRGB) => PixelFormat::RGB8_SRGB,
        (Rgba, U8, Cicp::SRGB) => PixelFormat::RGBA8_SRGB,
        (Gray, U8, Cicp::SRGB) => PixelFormat::GRAY8_SRGB,
        (GrayAlpha, U8, Cicp::SRGB) => PixelFormat::GRAYA8_SRGB,
        (Rgb, U16, Cicp::SRGB) => PixelFormat::RGB16_SRGB,
        (Rgba, U16, Cicp::SRGB) => PixelFormat::RGBA16_SRGB,
        (Gray, U16, Cicp::SRGB) => PixelFormat::GRAY16_SRGB,
        (Rgb, F32, c) if c == linear => PixelFormat::RGBF32_LINEAR,
        (Rgba, F32, c) if c == linear => PixelFormat::RGBAF32_LINEAR,
        (Gray, F32, c) if c == linear => PixelFormat::GRAYF32_LINEAR,
        (Rgb, F16, c) if c == linear => PixelFormat::RGBF16_LINEAR,
        (Rgba, F16, c) if c == linear => PixelFormat::RGBAF16_LINEAR,
        _ => return Err(unsupported()),
    })
}

/// Decode primary samples with explicit output and working-space ceilings.
/// A summary is advisory, never a substitute for the image's color metadata.
pub fn decode(bytes: &[u8], budget: u64, pulse: &dyn Pulse) -> Result<PixelBuf> {
    let (info, meta) = imij::probe(bytes).map_err(|e| at!(io::Error::other(e)))?;
    if meta.icc.is_some()
        || meta.orientation > 1
        || meta.gain_map.is_some()
        || meta.mastering_display.is_some()
        || meta.content_light_level.is_some()
        || meta.diffuse_white.is_some()
    {
        return Err(at!(io::Error::new(
            io::ErrorKind::Unsupported,
            "IMI requires metadata-aware rendering"
        )));
    }
    let fmt = format(&info)?;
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
    PixelBuf::from_bytes(pixels, info.width, info.height, fmt).map_err_at(io::Error::other)
}
