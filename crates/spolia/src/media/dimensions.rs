//! Header-only PNG, JPEG, WebP, GIF, and BMP dimension parsing from inline Base64 snippets.
//!
//! Decodes at most a 64 KiB header window so image dimension inspection never buffers whole attachments.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;

use crate::types::MAX_IMAGE_DIM;
use crate::types::json_util::prefix_window;

const FAST_HEADER_B64_CHARS: usize = 64;
const FAST_HEADER_DECODED_BYTES: usize = 48;
const MAX_HEADER_B64_CHARS: usize = 65_536;

fn is_jpeg_sof_marker(marker: u8) -> bool {
    matches!(
        marker,
        0xC0 | 0xC1 | 0xC2 | 0xC3 | 0xC5 | 0xC6 | 0xC7 | 0xC9 | 0xCA | 0xCB | 0xCD | 0xCE | 0xCF
    )
}

fn is_jpeg_standalone_marker(marker: u8) -> bool {
    matches!(marker, 0x01 | 0xD0..=0xD9)
}

fn decode_header_bytes(b64_data: &str) -> Option<Vec<u8>> {
    let snippet = prefix_window(b64_data, 0, MAX_HEADER_B64_CHARS);
    let mut compact = Vec::with_capacity(snippet.len());
    for &byte in snippet.as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/' | b'=') {
            compact.push(byte);
        }
    }
    let usable_len = compact.len() - (compact.len() % 4);
    if usable_len < 16 {
        return None;
    }
    BASE64_STANDARD.decode(&compact[..usable_len]).ok()
}

fn parse_png_dimensions(raw: &[u8]) -> Option<(u32, u32)> {
    if raw.len() >= 24 && &raw[..8] == b"\x89PNG\r\n\x1a\n" && &raw[12..16] == b"IHDR" {
        let width = u32::from_be_bytes([raw[16], raw[17], raw[18], raw[19]]);
        let height = u32::from_be_bytes([raw[20], raw[21], raw[22], raw[23]]);
        if width > 0 && width <= MAX_IMAGE_DIM && height > 0 && height <= MAX_IMAGE_DIM {
            return Some((width, height));
        }
    }
    None
}

fn parse_gif_dimensions(raw: &[u8]) -> Option<(u32, u32)> {
    if raw.len() >= 10 && (&raw[..6] == b"GIF87a" || &raw[..6] == b"GIF89a") {
        let width = u32::from(u16::from_le_bytes([raw[6], raw[7]]));
        let height = u32::from(u16::from_le_bytes([raw[8], raw[9]]));
        if width > 0 && width <= MAX_IMAGE_DIM && height > 0 && height <= MAX_IMAGE_DIM {
            return Some((width, height));
        }
    }
    None
}

fn parse_webp_dimensions(raw: &[u8]) -> Option<(u32, u32)> {
    if raw.len() < 25 || &raw[..4] != b"RIFF" || &raw[8..12] != b"WEBP" {
        return None;
    }
    let chunk_type = &raw[12..16];
    let (width, height) =
        if chunk_type == b"VP8 " && raw.len() >= 30 && &raw[23..26] == b"\x9d\x01\x2a" {
            let raw_w = u16::from_le_bytes([raw[26], raw[27]]);
            let raw_h = u16::from_le_bytes([raw[28], raw[29]]);
            (u32::from(raw_w & 0x3FFF), u32::from(raw_h & 0x3FFF))
        } else if chunk_type == b"VP8L" && raw[20] == 0x2F {
            let bits = u32::from_le_bytes([raw[21], raw[22], raw[23], raw[24]]);
            ((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1)
        } else if chunk_type == b"VP8X" && raw.len() >= 30 {
            let w = u32::from_le_bytes([raw[24], raw[25], raw[26], 0]) + 1;
            let h = u32::from_le_bytes([raw[27], raw[28], raw[29], 0]) + 1;
            (w, h)
        } else {
            (0, 0)
        };
    if width > 0 && width <= MAX_IMAGE_DIM && height > 0 && height <= MAX_IMAGE_DIM {
        Some((width, height))
    } else {
        None
    }
}

fn parse_jpeg_dimensions(raw: &[u8]) -> Option<(u32, u32)> {
    if raw.len() < 4 || raw[0] != 0xFF || raw[1] != 0xD8 {
        return None;
    }
    let mut idx = 2usize;
    let limit = raw.len();
    while idx < limit {
        while idx < limit && raw[idx] != 0xFF {
            idx += 1;
        }
        while idx < limit && raw[idx] == 0xFF {
            idx += 1;
        }
        if idx >= limit {
            return None;
        }
        let marker = raw[idx];
        idx += 1;
        if marker == 0x00 || is_jpeg_standalone_marker(marker) {
            continue;
        }
        if marker == 0xDA {
            return None;
        }
        if idx + 2 > limit {
            return None;
        }
        let seg_len = usize::from(u16::from_be_bytes([raw[idx], raw[idx + 1]]));
        if seg_len < 2 {
            return None;
        }
        if is_jpeg_sof_marker(marker) {
            if seg_len < 7 || idx + 7 > limit {
                return None;
            }
            let height = u32::from(u16::from_be_bytes([raw[idx + 3], raw[idx + 4]]));
            let width = u32::from(u16::from_be_bytes([raw[idx + 5], raw[idx + 6]]));
            if width > 0 && width <= MAX_IMAGE_DIM && height > 0 && height <= MAX_IMAGE_DIM {
                return Some((width, height));
            }
            return None;
        }
        idx = idx.saturating_add(seg_len);
    }
    None
}

fn parse_bmp_dimensions(raw: &[u8]) -> Option<(u32, u32)> {
    if raw.len() >= 26 && &raw[..2] == b"BM" {
        let width_signed = i32::from_le_bytes([raw[18], raw[19], raw[20], raw[21]]);
        let height_signed = i32::from_le_bytes([raw[22], raw[23], raw[24], raw[25]]);
        if width_signed > 0 {
            let width = width_signed as u32;
            let height = height_signed.unsigned_abs();
            if width <= MAX_IMAGE_DIM && height > 0 && height <= MAX_IMAGE_DIM {
                return Some((width, height));
            }
        }
    }
    None
}

fn decode_fast_header_stack(
    b64_data: &str,
    out: &mut [u8; FAST_HEADER_DECODED_BYTES],
) -> Option<(usize, bool)> {
    let snippet = prefix_window(b64_data, 0, MAX_HEADER_B64_CHARS);
    let mut b64_buf = [0u8; FAST_HEADER_B64_CHARS];
    let mut count = 0usize;
    let mut has_more = false;
    for &byte in snippet.as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/' | b'=') {
            if count < FAST_HEADER_B64_CHARS {
                b64_buf[count] = byte;
                count += 1;
            } else {
                has_more = true;
                break;
            }
        }
    }
    let usable_len = count - (count % 4);
    if usable_len < 16 {
        return None;
    }
    let decoded_len = BASE64_STANDARD
        .decode_slice(&b64_buf[..usable_len], out)
        .ok()?;
    Some((decoded_len, has_more))
}

/// Parses `(width, height)` pixel dimensions from an inline Base64 image header snippet.
///
/// Decodes only the first 64 Base64 characters onto the stack (`48` bytes, zero heap allocations)
/// to resolve PNG, WebP, GIF, BMP, and compact JPEGs immediately; falls back to the 64 KiB header
/// window solely for JPEGs whose SOF marker appears beyond the initial 48 bytes.
#[must_use]
pub fn parse_inline_image_dimensions(b64_data: &str) -> Option<(u32, u32)> {
    let mut stack_buf = [0u8; FAST_HEADER_DECODED_BYTES];
    let (head_len, has_more) = decode_fast_header_stack(b64_data, &mut stack_buf)?;
    let head = &stack_buf[..head_len];

    if let Some(dims) = parse_png_dimensions(head)
        .or_else(|| parse_webp_dimensions(head))
        .or_else(|| parse_gif_dimensions(head))
        .or_else(|| parse_bmp_dimensions(head))
    {
        return Some(dims);
    }

    if head.len() >= 2 && head[0] == 0xFF && head[1] == 0xD8 {
        if let Some(dims) = parse_jpeg_dimensions(head) {
            return Some(dims);
        }
        if has_more {
            let raw = decode_header_bytes(b64_data)?;
            return parse_jpeg_dimensions(&raw);
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_png_jpeg_stuffing_compact_vp8l_and_rejects_bad_sof() {
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&1280u32.to_be_bytes());
        png.extend_from_slice(&720u32.to_be_bytes());
        png.extend_from_slice(&[8, 2, 0, 0, 0]);
        assert_eq!(
            parse_inline_image_dimensions(&BASE64_STANDARD.encode(&png)),
            Some((1280, 720))
        );

        let packed: u32 = ((320u32 - 1) & 0x3FFF) | (((240u32 - 1) & 0x3FFF) << 14);
        let mut vp8l = Vec::new();
        vp8l.extend_from_slice(b"VP8L");
        vp8l.extend_from_slice(&6u32.to_le_bytes());
        vp8l.push(0x2F);
        vp8l.extend_from_slice(&packed.to_le_bytes());
        vp8l.push(0x00);
        let mut riff = Vec::new();
        riff.extend_from_slice(b"RIFF");
        riff.extend_from_slice(&((4 + vp8l.len()) as u32).to_le_bytes());
        riff.extend_from_slice(b"WEBP");
        riff.extend_from_slice(&vp8l);
        assert_eq!(riff.len(), 26);
        assert_eq!(
            parse_inline_image_dimensions(&BASE64_STANDARD.encode(&riff)),
            Some((320, 240))
        );

        let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0x00, 0xFF, 0xC0];
        jpeg.extend_from_slice(&11u16.to_be_bytes());
        jpeg.push(8);
        jpeg.extend_from_slice(&720u16.to_be_bytes());
        jpeg.extend_from_slice(&1280u16.to_be_bytes());
        jpeg.extend_from_slice(&[1, 1, 0x11, 0]);
        assert_eq!(
            parse_inline_image_dimensions(&BASE64_STANDARD.encode(&jpeg)),
            Some((1280, 720))
        );

        let bad_sof = [0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x04, 8, 1, 2, 3, 4, 5];
        assert_eq!(
            parse_inline_image_dimensions(&BASE64_STANDARD.encode(bad_sof)),
            None
        );
    }
}
