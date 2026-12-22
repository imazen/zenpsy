#![cfg(all(feature = "fast-ssim2", feature = "butteraugli"))]
#[path = "../../../tests/server.rs"]
mod server;
use how_far::NoPulse;
use imij::{ImageInfo, ImageRef, ImiEncoderConfig};
use imij_set::{EntryMetadata, Summary, Writer};
use server::Server;
use std::{fs, path::Path, process::Command};
use zencodec::encode::EncoderConfig;
use zenpixels::{PixelBuf, PixelFormat};
use zenpsy_api::{EvalOpts, Evaluation, score};
use zenpsy_runner::{
    Frame, archive,
    cache::DiskCache,
    range::{Http, Local, Options, Source},
};

fn image(delta: u8) -> PixelBuf {
    let data = (0..64 * 64 * 3)
        .map(|i| ((i * 31 + i / 41) as u8).wrapping_add(if i % 13 == 0 { delta } else { 0 }))
        .collect();
    PixelBuf::from_bytes(data, 64, 64, PixelFormat::RGB8_SRGB).unwrap()
}
fn fixture(a: &PixelBuf, b: &PixelBuf) -> Vec<u8> {
    let mut w = Writer::new(Vec::new());
    for (key, img) in [(1, a), (2, b)] {
        let info = ImageInfo::new(64, 64, imij::Channels::Rgb, imij::SampleType::U8);
        let bytes = ImiEncoderConfig::lossless()
            .with_threads(1)
            .with_effort(1.0)
            .encode_samples(
                ImageRef::packed(img.as_contiguous_bytes().unwrap(), &info),
                &imij::Metadata::default(),
            )
            .unwrap();
        let mut meta = EntryMetadata::default();
        meta.set_filename(Some(format!("img{key}")));
        let mut s = Summary::default();
        s.width = 64;
        s.height = 64;
        s.channels = 3;
        s.cicp = Some(info.cicp());
        w.insert_with_metadata(key, bytes.len() as u64, 0, s, &meta, &mut bytes.as_slice())
            .unwrap();
    }
    // Unselected payload keeps the archive larger than the index tail.
    w.insert(3, 262144, 0, Summary::default(), &mut std::io::repeat(11))
        .unwrap();
    w.finish().unwrap().0
}
fn cli(dir: &Path, args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_zenpsy"))
        .current_dir(dir)
        .args(["--cache-dir", "cache", "--max-threads", "1"])
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{args:?} {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn archive_http_local_and_direct_bits() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path();
    let (a, b) = (image(0), image(8));
    let data = fixture(&a, &b);
    let len = data.len();
    fs::write(path.join("test.imijset"), &data).unwrap();
    let server = Server::new(data, true, 0);
    let opts = EvalOpts::new().with_max_threads(1.try_into().unwrap());
    let direct = [
        score(
            &mut fast_ssim2::zenpsy::Ssimulacra2,
            &a.view(),
            &b.view(),
            opts,
        )
        .unwrap()
        .primary_score()
        .unwrap()
        .value,
        score(
            &mut butteraugli::ButteraugliMetric::new(),
            &a.view(),
            &b.view(),
            opts,
        )
        .unwrap()
        .primary_score()
        .unwrap()
        .value,
        #[cfg(feature = "zensim")]
        score(
            &mut zensim::zenpsy::ZenpsyMetric::new(zensim::ZensimProfile::A),
            &a.view(),
            &b.view(),
            opts,
        )
        .unwrap()
        .primary_score()
        .unwrap()
        .value,
    ];
    let metrics = if cfg!(feature = "zensim") {
        "fast-ssim2,butteraugli,zensim"
    } else {
        "fast-ssim2,butteraugli"
    };
    for input in ["test.imijset", &server.url()] {
        let plan = cli(
            path,
            &[input, "--pair", "1=2", "--plan", "--format", "json"],
        );
        let rows: serde_json::Value = serde_json::from_str(&plan).unwrap();
        assert!(rows[0]["score"].is_null());
        assert!(rows[0]["host_bytes"].as_u64().unwrap() > 0);
        assert!(rows[0]["prefetch"].as_str().unwrap().contains('@'));
        if input.starts_with("http") {
            assert_eq!(server.stats().1, 65537)
        }
        let json = cli(
            path,
            &[
                input,
                "--metrics",
                metrics,
                "--filename",
                "img1",
                "--filename",
                "img2",
                "--format",
                "json",
            ],
        );
        let values: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(values.as_array().unwrap().len(), direct.len());
        for (i, expected) in direct.iter().enumerate() {
            let actual = values[i]["score"].as_f64().unwrap();
            assert_eq!(expected.to_bits(), actual.to_bits());
            println!(
                "{} {} {:#018x}",
                values[i]["metric"],
                actual,
                actual.to_bits()
            );
        }
        assert!(!path.join("maps").exists());
    }
    assert!(server.stats().1 < len);
    let cache = DiskCache::open(path.join("stream"), 8192).unwrap();
    let options = Options::new(8192, 8192, 2.try_into().unwrap());
    for source in [
        Source::new(
            Local::open(path.join("test.imijset")).unwrap(),
            cache.clone(),
            options.clone(),
        )
        .unwrap(),
        Source::new(Http::open(&server.url()).unwrap(), cache.clone(), options).unwrap(),
    ] {
        let mut r = archive::Reader::open(source).unwrap();
        let mut listing = r.listing().unwrap();
        let mut dims = r.dimension_listing(64..=64, 64..=64).unwrap();
        for img in [&a, &b] {
            let e = listing.next(&mut r).unwrap().unwrap();
            assert_eq!(dims.next(&mut r).unwrap().unwrap().key(), e.key());
            let region = imij::region::RegionReader::open(r.entry_source(&e).unwrap()).unwrap();
            assert_eq!(region.info().cicp(), imij::Cicp::SRGB);
            let encoded = r.read_entry_bounded(&e, 65536).unwrap();
            let decoded = archive::decode(&encoded, 4 << 20, &NoPulse).unwrap();
            assert_eq!(
                img.as_contiguous_bytes().unwrap(),
                decoded.as_contiguous_bytes().unwrap()
            );
        }
    }
}

#[test]
fn local_codecs_maps_manifest_and_budget() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let a = image(0);
    let b = image(4);
    fs::create_dir(dir.join("c")).unwrap();
    fs::write(
        dir.join("a.png"),
        zenpng::PngEncoderConfig::default()
            .encode(a.as_view())
            .unwrap()
            .data(),
    )
    .unwrap();
    fs::write(
        dir.join("c/b.jpg"),
        zenjpeg::JpegEncoderConfig::default()
            .encode(b.as_view())
            .unwrap()
            .data(),
    )
    .unwrap();
    fs::write(
        dir.join("c/b.webp"),
        zenwebp::zencodec::WebpEncoderConfig::lossless()
            .encode(b.as_view())
            .unwrap()
            .data(),
    )
    .unwrap();
    fs::write(
        dir.join("pairs.csv"),
        "reference,candidate\na.png,c/b.jpg\na.png,c/b.webp\n",
    )
    .unwrap();
    let text = cli(dir, &["a.png", "c", "--format", "csv"]);
    assert_eq!(text.lines().count(), 5);
    assert!(text.contains("a.png,c/b.jpg,fast-ssim2,"));
    assert!(text.contains("a.png,c/b.webp,butteraugli,"));
    assert_eq!(
        text,
        cli(dir, &["--manifest", "pairs.csv", "--format", "csv"])
    );
    let maps = cli(dir, &["a.png", "c/b.jpg", "--maps"]);
    assert!(maps.contains("map "));
    assert_eq!(fs::read_dir(dir.join("maps")).unwrap().count(), 2);
    #[cfg(feature = "zensim")]
    assert!(cli(dir, &["a.png", "c/b.webp", "--metrics", "zensim"]).contains("zensim"));
    let result = Command::new(env!("CARGO_BIN_EXE_zenpsy"))
        .current_dir(dir)
        .args(["a.png", "c", "--max-ram", "1MiB"])
        .output()
        .unwrap();
    assert!(!result.status.success());
}

#[test]
fn bridge_rejects_unresolved_color_and_preserves_high_depth() {
    let mut info = ImageInfo::new(32, 32, imij::Channels::Rgb, imij::SampleType::U16);
    let pixels: Vec<_> = (0..32 * 32 * 3)
        .flat_map(|x| (x as u16).wrapping_mul(277).to_ne_bytes())
        .collect();
    let bytes = ImiEncoderConfig::lossless()
        .with_threads(1)
        .with_effort(1.0)
        .encode_samples(ImageRef::packed(&pixels, &info), &imij::Metadata::default())
        .unwrap();
    let frame = archive::decode(&bytes, 4 << 20, &NoPulse).unwrap();
    assert_eq!(frame.format(), &PixelFormat::RGB16_SRGB);
    assert_eq!(frame.as_contiguous_bytes().unwrap(), pixels);
    info.set_cicp(imij::Cicp::UNSPECIFIED);
    assert!(archive::format(&info).is_err());
    info.set_cicp(imij::Cicp {
        color_primaries: 99,
        transfer_characteristics: 99,
        matrix_coefficients: 0,
        full_range: true,
    });
    assert!(archive::format(&info).is_err());
    info.set_cicp(imij::Cicp::BT2100_PQ);
    assert_eq!(
        archive::format(&info).unwrap(),
        PixelFormat::RGB16_BT2100_PQ
    );
    info.set_cicp(imij::Cicp {
        color_primaries: 12,
        transfer_characteristics: 16,
        matrix_coefficients: 0,
        full_range: true,
    });
    let p3_pq = archive::format(&info).unwrap();
    assert_eq!(
        p3_pq.color().primaries(),
        Some(zenpixels::Primaries::DisplayP3)
    );
    assert_eq!(p3_pq.color().transfer(), Some(zenpixels::Transfer::Pq));
}

#[test]
fn display_p3_and_hdr_pq_imijset_end_to_end() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    // 1. Display P3 SDR imijset (Cicp 12/13/0 full) with saturated P3 red (negative linear G in BT.709).
    let p3_cicp = imij::Cicp {
        color_primaries: 12,
        transfer_characteristics: 13,
        matrix_coefficients: 0,
        full_range: true,
    };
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
    let mk_p3 = |delta: u8| -> PixelBuf {
        let mut data = Vec::with_capacity(64 * 64 * 3);
        for i in 0..64 * 64 {
            let r = 250u8.saturating_sub(((i * 7) % 40) as u8);
            let g = ((i * 3) % 12) as u8;
            let b = (((i * 11) % 30) as u8).wrapping_add(if i % 9 == 0 { delta } else { 0 });
            data.extend_from_slice(&[r, g, b]);
        }
        PixelBuf::from_bytes(data, 64, 64, p3_fmt.clone()).unwrap()
    };
    let (p3_ref, p3_dist) = (mk_p3(0), mk_p3(14));
    let mut w = Writer::new(Vec::new());
    for (key, img) in [(1u64, &p3_ref), (2u64, &p3_dist)] {
        let info =
            ImageInfo::new(64, 64, imij::Channels::Rgb, imij::SampleType::U8).with_cicp(p3_cicp);
        let bytes = ImiEncoderConfig::lossless()
            .with_threads(1)
            .with_effort(1.0)
            .encode_samples(
                ImageRef::packed(img.as_contiguous_bytes().unwrap(), &info),
                &imij::Metadata::default(),
            )
            .unwrap();
        let mut s = Summary::default();
        s.width = 64;
        s.height = 64;
        s.channels = 3;
        s.sample = 0;
        s.cicp = Some(p3_cicp);
        w.insert(key, bytes.len() as u64, 0, s, &mut bytes.as_slice())
            .unwrap();
    }
    fs::write(dir.join("p3.imijset"), w.finish().unwrap().0).unwrap();

    // Direct reference using unclamped working_linear() BT.709 (exact Display P3 gamut preserved).
    let opts = EvalOpts::new().with_max_threads(1.try_into().unwrap());
    let p3_ref_lin = zenpsy_api::convert::to_linear_bt709(&p3_ref.view(), None, opts)
        .unwrap()
        .into_owned()
        .unwrap();
    let p3_dist_lin = zenpsy_api::convert::to_linear_bt709(&p3_dist.view(), None, opts)
        .unwrap()
        .into_owned()
        .unwrap();
    let expected_ssim2 = score(
        &mut fast_ssim2::zenpsy::Ssimulacra2,
        &p3_ref_lin.view(),
        &p3_dist_lin.view(),
        opts,
    )
    .unwrap()
    .primary_score()
    .unwrap()
    .value;
    let expected_butter = score(
        &mut butteraugli::ButteraugliMetric::new(),
        &p3_ref_lin.view(),
        &p3_dist_lin.view(),
        opts,
    )
    .unwrap()
    .primary_score()
    .unwrap()
    .value;

    let out = cli(
        dir,
        &[
            "p3.imijset",
            "--pair",
            "1=2",
            "--metrics",
            "fast-ssim2,butteraugli",
            "--all-scores",
            "--format",
            "json",
        ],
    );
    let rows: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(rows.as_array().unwrap().len(), 2);
    assert_eq!(
        rows[0]["score"].as_f64().unwrap().to_bits(),
        expected_ssim2.to_bits()
    );
    assert_eq!(
        rows[1]["score"].as_f64().unwrap().to_bits(),
        expected_butter.to_bits()
    );
    assert_eq!(rows[1]["scores"].as_array().unwrap().len(), 2);

    // 2. HDR Display P3 PQ U16 imijset (Cicp 12/16/0 full) with HDR metadata.
    let pq_cicp = imij::Cicp {
        color_primaries: 12,
        transfer_characteristics: 16,
        matrix_coefficients: 0,
        full_range: true,
    };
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
    let mk_pq = |delta: u16| -> PixelBuf {
        let data: Vec<u8> = (0..64 * 64 * 3)
            .flat_map(|i| {
                let base = 16_000u16 + ((i * 53) % 32_000) as u16;
                let v = if i % 11 == 0 {
                    base.saturating_add(delta)
                } else {
                    base
                };
                v.to_ne_bytes()
            })
            .collect();
        PixelBuf::from_bytes(data, 64, 64, pq_fmt.clone()).unwrap()
    };
    let (pq_ref, pq_dist) = (mk_pq(0), mk_pq(1200));
    let mut wh = Writer::new(Vec::new());
    for (key, img) in [(10u64, &pq_ref), (20u64, &pq_dist)] {
        let info =
            ImageInfo::new(64, 64, imij::Channels::Rgb, imij::SampleType::U16).with_cicp(pq_cicp);
        let meta = imij::Metadata::default().with_content_light_level(
            zenpixels::ClliCodes::from_ten_thousandths(10_000_000, 4_000_000).to_be_bytes(),
        );
        let bytes = ImiEncoderConfig::lossless()
            .with_threads(1)
            .with_effort(1.0)
            .encode_samples(
                ImageRef::packed(img.as_contiguous_bytes().unwrap(), &info),
                &meta,
            )
            .unwrap();
        let mut s = Summary::default();
        s.width = 64;
        s.height = 64;
        s.channels = 3;
        s.sample = 1;
        s.cicp = Some(pq_cicp);
        wh.insert(key, bytes.len() as u64, 0, s, &mut bytes.as_slice())
            .unwrap();
    }
    fs::write(dir.join("hdr.imijset"), wh.finish().unwrap().0).unwrap();

    // Butteraugli MUST fail closed on HDR PQ without --hdr-diffuse-white.
    let refused = Command::new(env!("CARGO_BIN_EXE_zenpsy"))
        .current_dir(dir)
        .args([
            "--cache-dir",
            "cache",
            "--max-threads",
            "1",
            "hdr.imijset",
            "--pair",
            "10=20",
            "--metrics",
            "butteraugli",
        ])
        .output()
        .unwrap();
    assert!(!refused.status.success());

    // With explicit --hdr-diffuse-white 203 --intensity-target 203, Butteraugli scores HDR PQ cleanly.
    let hdr_out = cli(
        dir,
        &[
            "hdr.imijset",
            "--pair",
            "10=20",
            "--metrics",
            "butteraugli",
            "--hdr-diffuse-white",
            "203",
            "--intensity-target",
            "203",
            "--format",
            "json",
        ],
    );
    let hdr_rows: serde_json::Value = serde_json::from_str(&hdr_out).unwrap();
    let hdr_score = hdr_rows[0]["score"].as_f64().unwrap();
    assert!(hdr_score.is_finite() && hdr_score > 0.0);
}
