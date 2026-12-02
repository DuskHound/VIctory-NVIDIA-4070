//! The title's level-of-detail and culling settings, overridden at load
//! (`VICTORY_LOD_SCALE`, `VICTORY_SMALL_CULL`, `VICTORY_VEHICLE_LOD_BIAS`;
//! each off without it): fewer and cheaper draws for the submitting thread.
//!
//! Ported from lobomfz/VIctory-xmem `crates/victory-loader/src/detail.rs`
//! (GPL-3.0; sites found by ToLIManl/VIctory-Hydra, code theirs). Their
//! measurement (RTX 3060, 1080p): world draws 4,069 -> 2,674, median
//! 17.4 -> 21.7 fps; trustno1-coder/VIctory-NVIDIA#446 (RTX 3060, settings
//! file): 5,945 draws / 172 ms -> 4,212 / 125 ms.
//!
//! The title reads them from its own settings (`settings.xml` in its
//! storage); these switches do it without touching the title's files. The
//! places in `CSettingsManager::ApplySettings` (+0x22434a0,
//! game_scarlett_master.exe 1.0.2.1) that copy each value from the live
//! settings into the global the engine reads are made to store the value
//! asked for instead. Each place is compared byte for byte first and left
//! alone, said so, if it differs: safe on other executables.
//!
//! The title does not leave the scale there: something stores 1.0 into it
//! later (its LOD start-up, +0x1df5040, does; seen once, some 40 s into a
//! run), while the distance made of it stays. So [`apply_asked`] also keeps
//! the globals at what was asked for the rest of the run ([`hold`]).

/// A place to change: its offset in the image and the bytes there
/// (compared first; the replacement is at most as long).
pub(crate) struct Site {
    pub at: usize,
    pub what: &'static str,
    pub bytes: &'static [u8],
}

/// The global the engine reads the world LOD scale from.
pub(crate) const LOD_SCALE_GLOBAL: usize = 0xa15e200;
/// The distance detailed models reach, made of it.
pub(crate) const LOD_METRES_GLOBAL: usize = 0x6b520b0;
/// The small-object cull threshold's global.
pub(crate) const SMALL_CULL_GLOBAL: usize = 0x684984c;
/// The vehicle LOD bias's global.
pub(crate) const VEHICLE_LOD_BIAS_GLOBAL: usize = 0x8fe0850;

/// +0x224360a: `vmovss xmm0, [rsi+0xd4]` (the settings' `lodScale`) ;
/// `vmovss [+0xa15e200], xmm0`.
pub(crate) const LOD_SCALE: Site = Site {
    at: 0x224360a,
    what: "world LOD scale",
    bytes: &[
        0xc5, 0xfa, 0x10, 0x86, 0xd4, 0x00, 0x00, 0x00, // vmovss xmm0, [rsi+0xd4]
        0xc5, 0xfa, 0x11, 0x05, 0xe6, 0xab, 0xf1, 0x07, // vmovss [rip+0x7f1abe6], xmm0
    ],
};

/// +0x2243651: `vmovss xmm0, [rsi+0x10c]` (`smallCullThreshold`) ;
/// `vmovss [+0x684984c], xmm0`.
pub(crate) const SMALL_CULL: Site = Site {
    at: 0x2243651,
    what: "small-object cull threshold",
    bytes: &[
        0xc5, 0xfa, 0x10, 0x86, 0x0c, 0x01, 0x00, 0x00, // vmovss xmm0, [rsi+0x10c]
        0xc5, 0xfa, 0x11, 0x05, 0xeb, 0x61, 0x60, 0x04, // vmovss [rip+0x46061eb], xmm0
    ],
};

/// +0x2243720: `vmovss xmm0, [rsi+0x184]` (`vehicleLodBias`) ; `call
/// +0x5eef340`.
pub(crate) const VEHICLE_LOD_BIAS: Site = Site {
    at: 0x2243720,
    what: "vehicle LOD bias",
    bytes: &[
        0xc5, 0xfa, 0x10, 0x86, 0x84, 0x01, 0x00, 0x00, // vmovss xmm0, [rsi+0x184]
        0xe8, 0x13, 0xbc, 0xca, 0x03, // call +0x5eef340
    ],
};

/// `rel32` from the end of an instruction at image offset `next` to `to`.
fn rel(to: usize, next: usize) -> [u8; 4] {
    ((to as i64 - next as i64) as i32).to_le_bytes()
}

/// What goes at [`LOD_SCALE`] (16 bytes): `mov eax, scale ; mov
/// [+0xa15e200], eax ; vmovd xmm0, eax ; nop`, so the call after it is
/// handed the same value in `xmm0`.
pub(crate) fn lod_scale_code(scale: f32) -> Vec<u8> {
    let mut c = vec![0xb8];
    c.extend(scale.to_bits().to_le_bytes());
    c.extend([0x89, 0x05]);
    c.extend(rel(LOD_SCALE_GLOBAL, LOD_SCALE.at + c.len() + 4));
    c.extend([0xc5, 0xf9, 0x6e, 0xc0, 0x90]);
    c
}

/// `mov dword [rip+d], value` storing to `global` from an instruction at
/// `at`, padded with `nop` to `len` bytes.
fn store_code(at: usize, global: usize, value: f32, len: usize) -> Vec<u8> {
    let mut c = vec![0xc7, 0x05];
    // (The displacement counts from the end of the instruction, past its
    // four bytes of value.)
    c.extend(rel(global, at + c.len() + 8));
    c.extend(value.to_bits().to_le_bytes());
    c.resize(len, 0x90);
    c
}

/// What goes at [`SMALL_CULL`] (16 bytes): the threshold stored to its
/// global.
pub(crate) fn small_cull_code(threshold: f32) -> Vec<u8> {
    store_code(
        SMALL_CULL.at,
        SMALL_CULL_GLOBAL,
        threshold,
        SMALL_CULL.bytes.len(),
    )
}

/// What goes at [`VEHICLE_LOD_BIAS`] (13 bytes): the bias stored to the
/// global its setter writes, the setter not called.
pub(crate) fn vehicle_lod_bias_code(bias: f32) -> Vec<u8> {
    store_code(
        VEHICLE_LOD_BIAS.at,
        VEHICLE_LOD_BIAS_GLOBAL,
        bias,
        VEHICLE_LOD_BIAS.bytes.len(),
    )
}

/// A number in `range`; unset, empty, `0` or `off` is `None` (the title's
/// own value), as is anything else (said why).
fn asked(var: &str, range: std::ops::RangeInclusive<f32>) -> Option<f32> {
    let spec = std::env::var(var).ok()?;
    let value = parse(&spec, range.clone());
    if value.is_none() && !is_off(&spec) {
        eprintln!(
            "VIctory: {var}={spec}: expected {} to {}, or 0/off for the title's own",
            range.start(),
            range.end()
        );
    }
    value
}

fn is_off(spec: &str) -> bool {
    let s = spec.trim();
    s.is_empty() || s == "0" || s.eq_ignore_ascii_case("off")
}

pub(crate) fn parse(spec: &str, range: std::ops::RangeInclusive<f32>) -> Option<f32> {
    if is_off(spec) {
        return None;
    }
    spec.trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v != 0.0 && range.contains(v))
}

/// `VICTORY_LOD_SCALE=<s>`, 0.05 to 1.0.
pub(crate) fn asked_lod_scale() -> Option<f32> {
    asked("VICTORY_LOD_SCALE", 0.05..=1.0)
}

/// `VICTORY_SMALL_CULL=<t>`, 0.25 to 128 (the title's own 1.0).
pub(crate) fn asked_small_cull() -> Option<f32> {
    asked("VICTORY_SMALL_CULL", 0.25..=128.0)
}

/// `VICTORY_VEHICLE_LOD_BIAS=<b>`, -2 to 4 (the title's own 0.0).
pub(crate) fn asked_vehicle_lod_bias() -> Option<f32> {
    asked("VICTORY_VEHICLE_LOD_BIAS", -2.0..=4.0)
}

/// Whether any detail switch asks for anything.
pub fn on() -> bool {
    asked_lod_scale().is_some()
        || asked_small_cull().is_some()
        || asked_vehicle_lod_bias().is_some()
}

/// Keeps `held` (globals by their offsets, and their values) at those
/// values: looked at twice a second, put back if the title stored another.
#[cfg(windows)]
fn hold(base: usize, held: Vec<(usize, f32)>) {
    let spawned = std::thread::Builder::new()
        .name("victory-lod".into())
        .spawn(move || {
            let mut said = 0;
            loop {
                std::thread::sleep(std::time::Duration::from_millis(500));
                for &(offset, value) in &held {
                    let at = (base + offset) as *mut u32;
                    // SAFETY: an aligned global in the data of the title's
                    // image, which stays mapped; the title reads and writes
                    // it with plain 32-bit loads and stores as well.
                    let was = f32::from_bits(unsafe { at.read_volatile() });
                    if was == value {
                        continue;
                    }
                    // SAFETY: as above.
                    unsafe { at.write_volatile(value.to_bits()) };
                    if said < 16 {
                        said += 1;
                        tracing::info!(
                            global = format_args!("{offset:#x}"),
                            was,
                            now = value,
                            "detail: put back to what was asked"
                        );
                    }
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "detail: no thread to keep the values asked for");
    }
}

/// What a switch asks: the place, its code, and the globals kept at their
/// values.
#[cfg(windows)]
type Asked = (&'static Site, Vec<u8>, Vec<(usize, f32)>);

/// The places asked for, with their code and the globals to keep.
#[cfg(windows)]
fn asked_all() -> Vec<Asked> {
    let mut asked = Vec::new();
    if let Some(s) = asked_lod_scale() {
        asked.push((
            &LOD_SCALE,
            lod_scale_code(s),
            vec![(LOD_SCALE_GLOBAL, s), (LOD_METRES_GLOBAL, s.clamp(0.0, 1.0) * 950.0 + 50.0)],
        ));
    }
    if let Some(t) = asked_small_cull() {
        asked.push((&SMALL_CULL, small_cull_code(t), vec![(SMALL_CULL_GLOBAL, t)]));
    }
    if let Some(b) = asked_vehicle_lod_bias() {
        asked.push((
            &VEHICLE_LOD_BIAS,
            vehicle_lod_bias_code(b),
            vec![(VEHICLE_LOD_BIAS_GLOBAL, b)],
        ));
    }
    asked
}

/// Applies what the switches ask for, and keeps it so ([`hold`]).
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut held = Vec::new();
    for (site, code, keep) in asked_all() {
        if site.at + code.len() > size || code.len() > site.bytes.len() {
            tracing::warn!(what = site.what, "detail: outside the image; left alone");
            continue;
        }
        let at = base + site.at;
        // SAFETY: inside the image, checked above.
        let there: &[u8] = unsafe { std::slice::from_raw_parts(at as *const u8, site.bytes.len()) };
        if there != site.bytes {
            tracing::warn!(what = site.what, "detail: bytes differ; left alone");
            continue;
        }
        let mut old = 0;
        // SAFETY: the image stays mapped and nothing runs it yet.
        let ok = unsafe {
            VirtualProtect(at as *const _, code.len(), PAGE_EXECUTE_READWRITE, &mut old) != 0
        };
        if !ok {
            tracing::warn!(what = site.what, "detail: not made writable; left alone");
            continue;
        }
        // SAFETY: as above; the page is writable now.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
            for b in std::slice::from_raw_parts_mut((at + code.len()) as *mut u8, site.bytes.len() - code.len()) {
                *b = 0x90;
            }
            VirtualProtect(at as *const _, code.len(), old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at as *const _, code.len());
        }
        tracing::info!(what = site.what, "detail: applied");
        held.extend(keep);
    }
    if !held.is_empty() {
        hold(base, held);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lod_scale_code_stores_and_hands_on() {
        let c = lod_scale_code(0.35);
        assert_eq!(c.len(), 16);
        assert_eq!(&c[0..5], &[0xb8, 0x33, 0x33, 0xb3, 0x3e]);
        assert_eq!(&c[5..7], &[0x89, 0x05]);
        assert_eq!(&c[11..16], &[0xc5, 0xf9, 0x6e, 0xc0, 0x90]);
    }

    #[test]
    fn small_cull_code_pads_to_site() {
        let c = small_cull_code(3.5);
        assert_eq!(c.len(), SMALL_CULL.bytes.len());
        assert_eq!(&c[0..2], &[0xc7, 0x05]);
        assert_eq!(c[SMALL_CULL.bytes.len() - 1], 0x90);
    }

    #[test]
    fn vehicle_bias_code_pads_to_site() {
        let c = vehicle_lod_bias_code(1.5);
        assert_eq!(c.len(), VEHICLE_LOD_BIAS.bytes.len());
    }

    #[test]
    fn parse_accepts_range_rejects_rest() {
        assert_eq!(parse("0.35", 0.05..=1.0), Some(0.35));
        assert_eq!(parse("off", 0.05..=1.0), None);
        assert_eq!(parse("0", 0.05..=1.0), None);
        assert_eq!(parse("2.0", 0.05..=1.0), None);
        assert_eq!(parse("abc", 0.05..=1.0), None);
    }
}
