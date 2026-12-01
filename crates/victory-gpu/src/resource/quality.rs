//! `VICTORY_TEXTURE_QUALITY` = `full` (the default: unchanged) | `high` |
//! `medium`: host copies of large textures the title fills are made without
//! their top level(s), for the whole run, to take less of the card.
//!
//! - `high`: a texture whose top level is 2048 or more on a side loses that
//!   level.
//! - `medium`: one of 1024 or more loses its top level; one of 4096 or more
//!   its top two.
//! - `half`: every one of 256 or more loses its top level (half the
//!   resolution on each side).
//!
//! The cut is the level-offset mechanism the copies made from their small
//! levels use (`super::make_small`, `HostTexture::base`): the copy begins at
//! a later title level, views are remapped onto it
//! (`crate::descriptor::host` `from_base`: first level, level count and
//! min-LOD clamp shifted), uploads and copies into it map title levels to
//! its own (`super::host_target`). Unlike those copies, a cut one is never
//! marked small, never waits to grow, and is not replaced by one with the
//! levels a view asks for: `super::want_level`, `super::make_small` and
//! `super::grow_small_ranked` weigh the levels it has against
//! [`kept_from`], not against 0.
//!
//! Which textures: those whose copy begins at a level the host can have as
//! level 0 (`super::base_level`: a single 2D texture, not an array or a cube,
//! of one plane, one sample, several levels, no XOR layout, whole blocks),
//! placed by the title in its memory and filled by it (no target, depth or
//! unordered access; no clear value), one the texture pool takes
//! (`super::parkable`, the pool on), with held levels on
//! (`super::held_only`), not an alias of a target, and not one the host GPU
//! wrote. Textures of one level (most interface art and fonts), render
//! targets, video planes and levels-on-demand textures are left whole.
//!
//! Decided when the texture's first copy is made, and kept for the run
//! ([`super::Hosted::cut`]): every later copy of it (park moves, residency,
//! growing after a small copy) is cut the same.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{Resource, ResourceDesc, This, base_level, footprint, held_only, parkable};

/// The setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Quality {
    Full,
    High,
    Medium,
    Half,
}

impl Quality {
    /// The setting from the variable's value: `high`, `medium`; anything
    /// else (unset, empty, `full`, unknown) is full.
    pub(crate) fn parse(value: Option<&str>) -> Quality {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("high") => Quality::High,
            Some("medium") => Quality::Medium,
            Some("half") => Quality::Half,
            _ => Quality::Full,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Quality::Full => "full",
            Quality::High => "high",
            Quality::Medium => "medium",
            Quality::Half => "half",
        }
    }

    /// How many top levels a texture whose top level is `width` x `height`
    /// loses, by its longer side.
    pub(crate) fn dropped(self, width: u64, height: u32) -> u32 {
        let side = width.max(u64::from(height));
        match self {
            Quality::Full => 0,
            Quality::High => u32::from(side >= 2048),
            Quality::Medium if side >= 4096 => 2,
            Quality::Medium => u32::from(side >= 1024),
            Quality::Half => u32::from(side >= 256),
        }
    }
}

/// The run's setting (read once).
pub(crate) fn mode() -> Quality {
    static MODE: std::sync::OnceLock<Quality> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let q = Quality::parse(std::env::var("VICTORY_TEXTURE_QUALITY").ok().as_deref());
        if q != Quality::Full {
            tracing::info!(
                quality = q.name(),
                "texture quality: large textures' host copies are made without their top level(s) (VICTORY_TEXTURE_QUALITY)"
            );
        }
        q
    })
}

/// The level a host copy of a texture described by `desc` begins at with
/// quality `q`, by its description alone: 0 (whole) if it loses no level,
/// or cannot begin later ([`base_level`]: may give fewer levels than asked,
/// never more, and always leaves at least one).
pub(super) fn cut_of(desc: &ResourceDesc, q: Quality) -> u32 {
    let dropped = q.dropped(desc.width, desc.height);
    if dropped == 0 || u32::from(desc.mip_levels) <= dropped {
        return 0;
    }
    base_level(desc, dropped)
}

/// Whether a texture of description `desc` is of the kind the cut is for,
/// by what is known without taking a lock: placed by the title, one the
/// texture pool takes, held levels on.
fn kind_fits(r: &Resource) -> bool {
    r.host.placed.load(Relaxed)
        && held_only()
        && crate::pool::on()
        && parkable(&r.desc, r.host.clear.is_some(), crate::tiles::wanted())
}

/// The level texture `this`'s host copy begins at for the setting (0:
/// whole), decided at its first copy and kept for the run. Called where the
/// copy is made (`super::hosted_with`, under the copy's lock, for a placed
/// single 2D texture with held levels, not an alias).
pub(super) fn cut(this: This, r: &Resource) -> u32 {
    let kept = r.host.cut.load(Relaxed);
    if kept != 0 {
        return kept;
    }
    let q = mode();
    if q == Quality::Full || !kind_fits(r) || crate::texture::host_wrote(this as usize) {
        return 0;
    }
    let cut = cut_of(&r.desc, q);
    if cut != 0 {
        r.host.cut.store(cut, Relaxed);
    }
    cut
}

/// The level texture `r`'s copy begins at at least for the setting, as
/// decided at its first copy (0 before that, and for every texture with the
/// setting full).
pub(super) fn kept_from(r: &Resource) -> u32 {
    r.host.cut.load(Relaxed)
}

/// The level `r`'s copy will begin at for the setting: as decided, or as
/// [`cut`] would decide it if no copy did yet (an alias of a target aside).
pub(super) fn expected_cut(r: &Resource) -> u32 {
    match kept_from(r) {
        0 if mode() != Quality::Full
            && kind_fits(r)
            && !crate::texture::host_wrote(std::ptr::from_ref(r) as usize) =>
        {
            cut_of(&r.desc, mode())
        }
        kept => kept,
    }
}

/// The console-layout bytes of a copy of `r` with all its levels the
/// setting keeps: its whole size, less the top levels it loses.
pub(super) fn whole_bytes(r: &Resource) -> Option<u64> {
    let cut = expected_cut(r);
    footprint(&if cut == 0 { r.desc } else { r.desc.levels_from(cut) }).map(|f| f.size)
}

/// `len` bytes of texture `this` (as the texture pass weighs it), scaled to
/// what of them the setting keeps.
pub(crate) fn scaled_len(this: This, len: u64) -> u64 {
    if this.is_null() || mode() == Quality::Full {
        return len;
    }
    let r = super::resource(this);
    let cut = expected_cut(r);
    if cut == 0 {
        return len;
    }
    match (footprint(&r.desc), footprint(&r.desc.levels_from(cut))) {
        (Some(whole), Some(kept)) if whole.size > 0 => scale(len, kept.size, whole.size),
        _ => len,
    }
}

/// `len` x `kept` / `whole`, at least 1 for a nonzero `len`.
fn scale(len: u64, kept: u64, whole: u64) -> u64 {
    if len == 0 {
        return 0;
    }
    ((u128::from(len) * u128::from(kept.min(whole)) / u128::from(whole.max(1))) as u64).max(1)
}

/// What a copy beginning at `cut` saves against one beginning at `from`
/// (what it would have begun at without the setting), in console-layout
/// bytes.
pub(super) fn saved(desc: &ResourceDesc, from: u32, cut: u32) -> u64 {
    if cut <= from {
        return 0;
    }
    let size = |base: u32| footprint(&if base == 0 { *desc } else { desc.levels_from(base) }).map_or(0, |f| f.size);
    size(from).saturating_sub(size(cut))
}

/// Host copies alive made without their top level(s), and the bytes they
/// save; since the start: such copies made, and their bytes saved.
pub(crate) static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A cut copy saving `bytes` is made.
pub(super) fn made(bytes: u64) {
    COUNTS[0].fetch_add(1, Relaxed);
    COUNTS[1].fetch_add(bytes, Relaxed);
    COUNTS[2].fetch_add(1, Relaxed);
    COUNTS[3].fetch_add(bytes, Relaxed);
}

/// A cut copy kept alive under another texture object (a move): counted
/// alive again, not as made.
pub(super) fn alive(bytes: u64) {
    COUNTS[0].fetch_add(1, Relaxed);
    COUNTS[1].fetch_add(bytes, Relaxed);
}

/// A cut copy saving `bytes` is gone.
pub(super) fn gone(bytes: u64) {
    COUNTS[0].fetch_sub(1, Relaxed);
    COUNTS[1].fetch_sub(bytes, Relaxed);
}

/// Frames between two lines.
const EVERY: u64 = 600;

/// The line every [`EVERY`] frames with the setting not full (texture
/// passes call it).
pub(crate) fn report(frame: u64) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let q = mode();
    if q == Quality::Full {
        return;
    }
    let last = LAST.load(Relaxed);
    if frame < last.saturating_add(EVERY) || LAST.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let [alive, saved, made, made_saved] = COUNTS.each_ref().map(|n| n.load(Relaxed));
    tracing::info!(
        "texture quality {} (VICTORY_TEXTURE_QUALITY), frame {frame}: textures reduced now {alive}, {} MB saved versus full; \
         since the start {made} reduced copies made, {} MB saved at their making",
        q.name(),
        saved >> 20,
        made_saved >> 20,
    );
}

#[cfg(test)]
mod tests {
    use super::super::tests::texture;
    use super::*;

    const BC7: u32 = 98;
    const RGBA8: u32 = 28;

    #[test]
    fn the_setting_is_read_from_its_value() {
        assert_eq!(Quality::parse(None), Quality::Full);
        assert_eq!(Quality::parse(Some("")), Quality::Full);
        assert_eq!(Quality::parse(Some("full")), Quality::Full);
        assert_eq!(Quality::parse(Some("low")), Quality::Full);
        assert_eq!(Quality::parse(Some(" HIGH ")), Quality::High);
        assert_eq!(Quality::parse(Some("medium")), Quality::Medium);
        assert_eq!(Quality::parse(Some("Half")), Quality::Half);
    }

    #[test]
    fn levels_dropped_by_the_longer_side() {
        use Quality::*;
        for (w, h, full, high, medium) in [
            (512u64, 512u32, 0, 0, 0),
            (1023, 1023, 0, 0, 0),
            (1024, 1024, 0, 0, 1),
            (1024, 256, 0, 0, 1),
            (256, 1024, 0, 0, 1),
            (2047, 2047, 0, 0, 1),
            (2048, 2048, 0, 1, 1),
            (2048, 64, 0, 1, 1),
            (4095, 4095, 0, 1, 1),
            (4096, 4096, 0, 1, 2),
            (8192, 8192, 0, 1, 2),
        ] {
            assert_eq!((Full.dropped(w, h), High.dropped(w, h), Medium.dropped(w, h)), (full, high, medium), "{w}x{h}");
        }
        for (w, h, half) in [(128u64, 128u32, 0), (255, 255, 0), (256, 256, 1), (256, 16, 1), (16, 256, 1), (8192, 8192, 1)] {
            assert_eq!(Half.dropped(w, h), half, "{w}x{h}");
        }
    }

    #[test]
    fn a_cut_begins_where_the_host_can_begin() {
        // 2048x2048 BC7, 12 levels: high and medium both drop one.
        let desc = texture(2048, 2048, BC7, 12);
        assert_eq!(cut_of(&desc, Quality::Full), 0);
        assert_eq!(cut_of(&desc, Quality::High), 1);
        assert_eq!(cut_of(&desc, Quality::Medium), 1);
        // 4096x4096: medium two levels, high one.
        let big = texture(4096, 4096, BC7, 13);
        assert_eq!(cut_of(&big, Quality::High), 1);
        assert_eq!(cut_of(&big, Quality::Medium), 2);
        assert_eq!(cut_of(&big, Quality::Medium), base_level(&big, 2));
        // 1024 only under medium.
        let mid = texture(1024, 1024, RGBA8, 11);
        assert_eq!(cut_of(&mid, Quality::High), 0);
        assert_eq!(cut_of(&mid, Quality::Medium), 1);
        // Too small for any but half.
        assert_eq!(cut_of(&texture(512, 512, BC7, 10), Quality::Medium), 0);
        assert_eq!(cut_of(&texture(512, 512, BC7, 10), Quality::Half), 1);
        assert_eq!(cut_of(&texture(256, 256, RGBA8, 9), Quality::Half), 1);
        assert_eq!(cut_of(&texture(128, 128, RGBA8, 8), Quality::Half), 0);
        // Half: one level whatever the size.
        assert_eq!(cut_of(&big, Quality::Half), 1);
    }

    #[test]
    fn textures_left_whole() {
        // One level (interface art, fonts): nothing to drop to.
        assert_eq!(cut_of(&texture(4096, 4096, BC7, 1), Quality::Medium), 0);
        assert_eq!(cut_of(&texture(4096, 4096, BC7, 1), Quality::Half), 0);
        // Two levels at 4096: medium would drop both; left whole.
        assert_eq!(cut_of(&texture(4096, 4096, BC7, 2), Quality::Medium), 0);
        // An array, a cube: never cut.
        let array = ResourceDesc { depth_or_array_size: 6, ..texture(2048, 2048, BC7, 12) };
        assert_eq!(cut_of(&array, Quality::Medium), 0);
        // A render target, depth or unordered access texture: never cut.
        for flags in [1, 2, 4] {
            let target = ResourceDesc { flags, ..texture(2048, 2048, RGBA8, 12) };
            assert_eq!(cut_of(&target, Quality::High), 0, "flags {flags}");
        }
        // Several samples.
        let msaa = ResourceDesc { sample_count: 4, ..texture(2048, 2048, RGBA8, 12) };
        assert_eq!(cut_of(&msaa, Quality::High), 0);
        // A 3D texture.
        let volume = ResourceDesc { dimension: 4, ..texture(2048, 2048, RGBA8, 12) };
        assert_eq!(cut_of(&volume, Quality::High), 0);
    }

    #[test]
    fn the_cut_copy_is_the_smaller_levels() {
        let desc = texture(4096, 4096, BC7, 13);
        let cut = desc.levels_from(cut_of(&desc, Quality::Medium));
        assert_eq!((cut.width, cut.height, cut.mip_levels), (1024, 1024, 11));
        let whole = footprint(&desc).unwrap().size;
        let kept = footprint(&cut).unwrap().size;
        // Two levels of four: about a sixteenth is left.
        assert!(kept * 14 < whole && kept * 18 > whole, "{kept} of {whole}");
        assert_eq!(saved(&desc, 0, 2), whole - kept);
        assert_eq!(saved(&desc, 2, 2), 0);
        assert_eq!(saved(&desc, 3, 2), 0, "a copy begun later saves nothing more");
        // Against a copy begun at 1 by its views, only the second level.
        assert_eq!(saved(&desc, 1, 2), footprint(&desc.levels_from(1)).unwrap().size - kept);
    }

    #[test]
    fn lengths_scale_by_what_is_kept() {
        assert_eq!(scale(0, 1, 4), 0);
        assert_eq!(scale(400, 100, 400), 100);
        assert_eq!(scale(1, 1, 1000), 1);
        assert_eq!(scale(400, 800, 400), 400, "never more than whole");
    }
}
