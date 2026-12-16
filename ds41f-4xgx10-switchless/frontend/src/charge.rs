//! The memory lend's per-call charge: an upper bound of what a media
//! worker call may use, by format, from the image's header, for a first look (`verify`) and for a pixel call (full decode, RGB copy,
//! pad). The same rule as the worker's `charge_of` (tools/vision/media_worker.py); both are held to the shared table
//! tools/vision/charge_cases.json.

/// What a call is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Image,
    /// a fetch-only call: a URL's bytes, no decode
    Fetch,
    /// a clip's frames
    Clip,
}

/// The rule's inputs, from an image's header (nothing decoded).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fields {
    pub kind: Kind,
    /// "PNG", "JPEG", "GIF", "WEBP"
    pub format: &'static str,
    pub width: u64,
    pub height: u64,
    pub file_bytes: u64,
    /// PNG: a decoded pixel's bytes in Pillow (1 for grey and palette of 8 bits or fewer, else 4)
    pub bpp: u64,
    /// PNG: Adam7
    pub interlaced: bool,
    /// JPEG: a progressive start of frame
    pub progressive: bool,
    /// JPEG: its components (1 grey, 3 colour, 4 CMYK)
    pub components: u64,
    /// WebP: an animation
    pub animated: bool,
}

/// A call's charge: a first look's and a pixel call's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Charge {
    pub look: u64,
    pub pixel: u64,
}

const MIB: u64 = 1 << 20;
/// Every row's slack: room for the decoder's own buffers beyond the counted ones.
pub const SLACK: u64 = 32 * MIB;
/// The padded output at its largest: 9,216 patches of 588 B.
pub const OUT: u64 = 9216 * 588;
/// A baseline JPEG's working strip at a first look.
pub const STRIP: u64 = MIB;
/// A fetch-only call: the download (at most 32 MiB) and its send.
pub const FETCH: u64 = 32 * MIB + 2 * MIB;
/// A clip: its measured worst case (a 128 MiB clip by URL: 202 MiB) and the slack.
pub const CLIP: u64 = 202 * MIB + SLACK;

pub fn charge_of(f: &Fields) -> Charge {
    let same = |c| Charge { look: c, pixel: c };
    match f.kind {
        Kind::Fetch => return same(FETCH),
        Kind::Clip => return same(CLIP),
        Kind::Image => {}
    }
    // every product and sum saturates: a header's sides are the client's numbers, and a wrapped charge would fit any lease
    let sum = |xs: &[u64]| xs.iter().fold(0u64, |a, &x| a.saturating_add(x));
    let (b, px) = (f.file_bytes, f.width.saturating_mul(f.height));
    let px4 = px.saturating_mul(4);
    match f.format {
        "PNG" => {
            let decoded = px.saturating_mul(f.bpp).saturating_mul(if f.interlaced { 2 } else { 1 }); // an Adam7 image is decoded whole, then merged
            Charge { look: sum(&[b, 2 * MIB, SLACK]), pixel: sum(&[b, decoded, px4, OUT, SLACK]) }
        }
        "JPEG" => {
            let coef = if f.progressive { px.saturating_mul(f.components).saturating_mul(2) } else { 0 }; // libjpeg's whole coefficient buffer
            let draft = px / 64 * 4;
            Charge { look: sum(&[b, coef, draft, STRIP, SLACK]), pixel: sum(&[b, coef, px4, px4, OUT, SLACK]) }
        }
        "GIF" => Charge { look: sum(&[b, px4, SLACK]), pixel: sum(&[b, px4, px4, OUT, SLACK]) },
        "WEBP" => {
            // Pillow decodes every WebP with libwebp's animation decoder: the canvases,
            // the frame and the image are all alive at once
            // (tools/vision/charge_peak.py: 16.0 B a pixel), and the file is held twice
            let load = px4.saturating_mul(4);
            Charge { look: sum(&[b, b, load, SLACK]), pixel: sum(&[b, b, load, OUT, SLACK]) }
        }
        _ => same(u64::MAX), // no header of the four formats: nothing fits, the call is refused before it goes
    }
}

/// The rule's inputs from an image's first bytes and its whole size; None when the bytes are no header of the four formats.
pub fn fields_of(head: &[u8], file_bytes: u64) -> Option<Fields> {
    let (width, height) = crate::vision::header_size(head)?;
    let mut f = Fields { kind: Kind::Image, format: "", width, height, file_bytes, bpp: 4, interlaced: false, progressive: false, components: 3, animated: false };
    if head.starts_with(b"\x89PNG") {
        let (depth, colour, interlace) = (*head.get(24)?, *head.get(25)?, *head.get(28)?);
        f.format = "PNG";
        f.bpp = if matches!(colour, 0 | 3) && depth <= 8 { 1 } else { 4 };
        f.interlaced = interlace == 1;
    } else if head.starts_with(b"GIF8") {
        f.format = "GIF";
    } else if head.starts_with(b"RIFF") {
        f.format = "WEBP";
        f.animated = head.get(12..16) == Some(&b"VP8X"[..]) && head.get(20).is_some_and(|x| x & 0x02 != 0);
    } else {
        f.format = "JPEG";
        let (sof, components) = jpeg_frame(head)?;
        f.progressive = matches!(sof, 0xc2 | 0xc6 | 0xca | 0xce);
        f.components = components as u64;
    }
    Some(f)
}

/// A JPEG's start-of-frame marker and its components (the same walk as `vision::header_size`).
fn jpeg_frame(b: &[u8]) -> Option<(u8, u8)> {
    let be16 = |i: usize| b.get(i..i + 2).map(|x| u16::from_be_bytes([x[0], x[1]]) as usize);
    let mut i = 2;
    loop {
        if *b.get(i)? != 0xff {
            return None;
        }
        while *b.get(i)? == 0xff {
            i += 1;
        }
        let m = *b.get(i)?;
        i += 1;
        match m {
            0x01 | 0xd0..=0xd8 => continue,
            0xd9 | 0xda => return None,
            0xc0..=0xcf if !matches!(m, 0xc4 | 0xc8 | 0xcc) => return Some((m, *b.get(i + 7)?)),
            _ => i += be16(i)?,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    const CASES: &str = include_str!("../../tools/vision/charge_cases.json");

    fn fields(c: &Value) -> Fields {
        let kind = match c["kind"].as_str().unwrap() {
            "fetch" => Kind::Fetch,
            "clip" => Kind::Clip,
            _ => Kind::Image,
        };
        let fmt = match c["format"].as_str().unwrap_or("") {
            "PNG" => "PNG",
            "JPEG" => "JPEG",
            "GIF" => "GIF",
            "WEBP" => "WEBP",
            _ => "",
        };
        let u = |k: &str| c[k].as_u64().unwrap_or(0);
        let b = |k: &str| c[k].as_bool().unwrap_or(false);
        Fields { kind, format: fmt, width: u("width"), height: u("height"), file_bytes: u("file_bytes"), bpp: u("bpp"), interlaced: b("interlaced"),
                 progressive: b("progressive"), components: u("components"), animated: b("animated") }
    }

    /// One rule with the worker's: every case of the shared table, a first look and a pixel call.
    #[test]
    fn the_shared_table() {
        let t: Value = serde_json::from_str(CASES).unwrap();
        let cases = t["cases"].as_array().unwrap();
        assert!(cases.len() >= 19);
        for c in cases {
            let got = charge_of(&fields(c));
            assert_eq!((got.look, got.pixel), (c["look"].as_u64().unwrap(), c["pixel"].as_u64().unwrap()), "{}", c["name"]);
        }
    }

    fn png(w: u32, h: u32, depth: u8, colour: u8, interlace: u8) -> Vec<u8> {
        let mut v = b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR".to_vec();
        v.extend(w.to_be_bytes());
        v.extend(h.to_be_bytes());
        v.extend([depth, colour, 0, 0, interlace, 0, 0, 0, 0]);
        v
    }

    fn jpeg(w: u16, h: u16, sof: u8, components: u8) -> Vec<u8> {
        // SOI, an APP0 of 16 bytes, then the start of frame
        let mut v = vec![0xff, 0xd8, 0xff, 0xe0, 0, 16];
        v.extend([0u8; 14]);
        v.extend([0xff, sof, 0, 8 + 3 * components as u8, 8]);
        v.extend(h.to_be_bytes());
        v.extend(w.to_be_bytes());
        v.push(components);
        v
    }

    /// The rule's inputs, read from a header.
    #[test]
    fn fields_from_headers() {
        let f = fields_of(&png(40, 30, 8, 2, 0), 1000).unwrap();
        assert_eq!((f.format, f.width, f.height, f.bpp, f.interlaced, f.file_bytes), ("PNG", 40, 30, 4, false, 1000));
        assert_eq!(fields_of(&png(40, 30, 8, 3, 0), 1).unwrap().bpp, 1, "palette");
        assert_eq!(fields_of(&png(40, 30, 8, 0, 0), 1).unwrap().bpp, 1, "8-bit grey");
        assert_eq!(fields_of(&png(40, 30, 16, 0, 0), 1).unwrap().bpp, 4, "16-bit grey: Pillow's I, 4 B");
        assert_eq!(fields_of(&png(40, 30, 8, 4, 0), 1).unwrap().bpp, 4, "grey and alpha");
        assert!(fields_of(&png(40, 30, 8, 6, 1), 1).unwrap().interlaced);
        let j = fields_of(&jpeg(64, 48, 0xc0, 3), 1).unwrap();
        assert_eq!((j.format, j.width, j.height, j.progressive, j.components), ("JPEG", 64, 48, false, 3));
        assert!(fields_of(&jpeg(64, 48, 0xc2, 3), 1).unwrap().progressive);
        assert_eq!(fields_of(&jpeg(64, 48, 0xc2, 4), 1).unwrap().components, 4);
        let mut gif = b"GIF89a".to_vec();
        gif.extend(32u16.to_le_bytes());
        gif.extend(16u16.to_le_bytes());
        let g = fields_of(&gif, 1).unwrap();
        assert_eq!((g.format, g.width, g.height), ("GIF", 32, 16));
        // a WebP VP8X header with its animation bit
        let mut webp = b"RIFF\0\0\0\0WEBPVP8X\x0a\0\0\0".to_vec();
        webp.extend([0x02u8, 0, 0, 0]);
        webp.extend([31, 0, 0, 15, 0, 0]);
        let w = fields_of(&webp, 1).unwrap();
        assert_eq!((w.format, w.width, w.height, w.animated), ("WEBP", 32, 16, true));
        assert!(fields_of(b"not an image", 1).is_none());
    }

    /// The largest pixel call any legal image can need covers every case of the table.
    #[test]
    fn the_largest_pixel_charge_covers_the_table() {
        let t: Value = serde_json::from_str(CASES).unwrap();
        let most = t["cases"].as_array().unwrap().iter().map(|c| c["pixel"].as_u64().unwrap()).max().unwrap();
        assert!(largest_pixel_charge(8192, 32 << 20) >= most);
    }
}

/// The largest pixel call a legal image can need: a WebP or
/// progressive CMYK JPEG at the side limit, the most file bytes.
pub fn largest_pixel_charge(side: u64, max_bytes: u64) -> u64 {
    let of = |format, progressive, components| {
        charge_of(&Fields { kind: Kind::Image, format, width: side, height: side, file_bytes: max_bytes, bpp: 4, interlaced: false, progressive, components, animated: false }).pixel
    };
    of("JPEG", true, 4).max(of("WEBP", false, 3))
}
