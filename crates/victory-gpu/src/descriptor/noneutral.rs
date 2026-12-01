//! `VICTORY_NO_NEUTRAL` (off by default; nothing here changes what a slot
//! shows while it is off, only counters are kept): no texture slot shows the
//! neutral stand-in ([`super::host`]'s `neutral_for`, gray 0x80, which lit
//! surfaces turn white: discussion 4669's one-frame white faces and white-cube
//! bushes) where a draw can read it.
//!
//! Where a slot would show the neutral texture until its texture's upload has
//! run, in this order:
//!
//! (a) Upload before the first read: a slot a draw reads through its table
//!     (a list's dynamic slot) whose view could not be made before the
//!     draw's own texture work is made again after it: that work recorded the
//!     texture's upload in the draw's list, ahead of the draw
//!     ([`Way::Upload`]). Slots shaders pick from the heap by an index they
//!     compute have no draw that declares them: nothing can be recorded
//!     ahead of their reads, they go to (b).
//! (b) A tiny copy of the right texture ([`tiny_view`], [`Way::Tiny`]): its
//!     smallest level of at most [`TINY_TEXELS`] texels a side, detiled on
//!     the CPU from title memory into a texture the CPU writes directly
//!     (a custom heap, write-combined, in the PC's memory), whole before the
//!     slot is written, so that every list (also one sent before, which reads
//!     the slot by index) reads the right texture at low detail. Made again
//!     only when its bytes changed ([`CACHE`]).
//! (c) Kept ([`Way::Kept`]): the slot goes on showing the texture it showed
//!     (of its dimension), as `VICTORY_KEEP_SHOWN=2`, where (b) cannot be
//!     made (layout or format not known, an XOR mode, a 1D or 3D view, more
//!     than [`MOST_SLICES`] slices, memory not mapped or all zeros).
//!
//! `=1`: the above where the neutral texture would show; a slot that showed
//! another texture of its dimension keeps it as `VICTORY_KEEP_SHOWN` says.
//! `=2`: also there the tiny copy of the right texture is shown rather than
//! another texture (only another view of the very texture is kept).
//!
//! Neither possible: the neutral texture, counted ([`Counters`]). A slot the
//! host lets go of (its memory unmapped for 3 s, another texture's memory,
//! evicted) is not touched: the title does not read those.
//!
//! Every 600 frames a line says what was done (`textures meanwhile`).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::View;

/// `VICTORY_NO_NEUTRAL`: 0 off (the default), 1 or 2 ([`self`]).
pub(crate) fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_mode(std::env::var("VICTORY_NO_NEUTRAL").ok().as_deref()))
}

fn parse_mode(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

pub(crate) fn on() -> bool {
    mode() > 0
}

/// What a texture slot shows while its texture is not ready.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Way {
    /// The texture itself, ready (its host copy holds its bytes, or their
    /// upload runs before anything reads the slot).
    Ready,
    /// (a) Made after the reading draw's list recorded the upload.
    Upload,
    /// (b) The tiny copy of the right texture.
    Tiny,
    /// (c) What the slot showed.
    Kept,
    /// The neutral texture (or null): nothing else was possible.
    Neutral,
}

/// What a slot showed before ([`decide`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Before {
    /// Nothing a shader of this view can read: no texture, null, the
    /// neutral texture, a texture of another dimension, a buffer.
    Nothing,
    /// Another view of the very texture.
    Same,
    /// Another texture of the view's dimension, which `VICTORY_KEEP_SHOWN`
    /// keeps (`kept`) or not.
    Other { kept: bool },
}

/// What is known of a slot that is written with a texture view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Facts {
    /// The texture can be shown at once.
    pub(crate) ready: bool,
    /// (a) is possible: a draw reads the slot and its upload is recorded in
    /// the draw's list before it.
    pub(crate) upload: bool,
    /// (b) is possible (asked lazily: [`decide`] asks only when it needs to).
    pub(crate) before: Before,
}

/// The decision ([`self`]): `tiny` makes the tiny copy and tells whether it
/// could; called at most once, and only when (b) is what remains.
pub(crate) fn decide(mode: u8, facts: Facts, tiny: impl FnOnce() -> bool) -> Way {
    if facts.ready {
        return Way::Ready;
    }
    if facts.before == Before::Same {
        // The right texture, at the levels it had: better than (a) or (b).
        return Way::Kept;
    }
    let kept = matches!(facts.before, Before::Other { kept: true });
    if mode == 0 {
        return if kept { Way::Kept } else { Way::Neutral };
    }
    if facts.upload {
        return Way::Upload;
    }
    if kept && mode == 1 {
        return Way::Kept;
    }
    if tiny() {
        return Way::Tiny;
    }
    // (c): what it showed, of its dimension, even where `VICTORY_KEEP_SHOWN`
    // would not keep it (gray reads white; another texture of the same
    // dimension at least reads as a texture).
    if matches!(facts.before, Before::Other { .. }) {
        return Way::Kept;
    }
    Way::Neutral
}

/// Where a slot was written ([`Counters`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Site {
    /// A title slot written with a view of a texture not made yet, made by
    /// the texture pass or a draw later (`HostHeap::mirror`, `later`).
    Later,
    /// A title slot made at once whose view the host could not make.
    AtOnce,
    /// A title slot shown after its texture's upload (`VICTORY_SHOW_AFTER`).
    ShowAfter,
    /// A title slot of a texture made while lists sent before may still run
    /// (`VICTORY_SHOW_NEW_LATER`).
    NewLater,
    /// A draw's table copy (a dynamic slot): read by the draw if it declares
    /// the entry.
    Table,
}

const SITES: usize = 5;

/// Counters since the start, by [`Site`] where they have one.
pub(crate) struct Counters {
    pub(crate) written: [AtomicU64; SITES],
    pub(crate) ready: [AtomicU64; SITES],
    pub(crate) upload: AtomicU64,
    pub(crate) tiny: [AtomicU64; SITES],
    pub(crate) kept: [AtomicU64; SITES],
    pub(crate) neutral: [AtomicU64; SITES],
    /// Neutral in a table slot the draw declares: read by a draw for sure.
    pub(crate) neutral_read: AtomicU64,
    /// Neutral title slots a shader marked since (`VICTORY_SAMPLED_MARKS=1`):
    /// read by a draw (at most; the mark may be of the texture after it).
    pub(crate) neutral_marked: AtomicU64,
    /// ... not marked; the marks could not say (off, or no readback).
    pub(crate) neutral_unmarked: AtomicU64,
    pub(crate) neutral_unknown: AtomicU64,
    /// Tiny copies made, found in [`CACHE`], and why one could not be made
    /// ([`NoTiny`]).
    pub(crate) tiny_made: AtomicU64,
    pub(crate) tiny_cached: AtomicU64,
    pub(crate) no_tiny: [AtomicU64; NO_TINY],
    /// Nanoseconds spent on (a) and (b).
    pub(crate) upload_ns: AtomicU64,
    pub(crate) tiny_ns: AtomicU64,
    pub(crate) tiny_most_ns: AtomicU64,
}

pub(crate) static COUNTS: Counters = Counters {
    written: [const { AtomicU64::new(0) }; SITES],
    ready: [const { AtomicU64::new(0) }; SITES],
    upload: AtomicU64::new(0),
    tiny: [const { AtomicU64::new(0) }; SITES],
    kept: [const { AtomicU64::new(0) }; SITES],
    neutral: [const { AtomicU64::new(0) }; SITES],
    neutral_read: AtomicU64::new(0),
    neutral_marked: AtomicU64::new(0),
    neutral_unmarked: AtomicU64::new(0),
    neutral_unknown: AtomicU64::new(0),
    tiny_made: AtomicU64::new(0),
    tiny_cached: AtomicU64::new(0),
    no_tiny: [const { AtomicU64::new(0) }; NO_TINY],
    upload_ns: AtomicU64::new(0),
    tiny_ns: AtomicU64::new(0),
    tiny_most_ns: AtomicU64::new(0),
};

/// Counts a slot written at `site` and what it showed (`way`). `index`: a
/// title slot's, watched for the marks when it shows the neutral texture;
/// `read`: a table slot the draw declares.
pub(crate) fn count(site: Site, way: Way, index: Option<u32>, read: bool) {
    let s = site as usize;
    let c = &COUNTS;
    c.written[s].fetch_add(1, Relaxed);
    match way {
        Way::Ready => c.ready[s].fetch_add(1, Relaxed),
        Way::Upload => c.upload.fetch_add(1, Relaxed),
        Way::Tiny => c.tiny[s].fetch_add(1, Relaxed),
        Way::Kept => c.kept[s].fetch_add(1, Relaxed),
        Way::Neutral => {
            if read {
                c.neutral_read.fetch_add(1, Relaxed);
            }
            if let Some(index) = index {
                watch(index);
            }
            c.neutral[s].fetch_add(1, Relaxed)
        }
    };
}

/// Title slots given the neutral texture as the host let their texture go
/// (its memory unmapped for 3 s, another texture's memory now, evicted):
/// left as they were, the title reads them no more.
pub(crate) static LET_GO: AtomicU64 = AtomicU64::new(0);

/// What a title slot given the neutral texture showed until then.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Showed {
    /// Nothing (a null view): never made, or made null.
    Nothing,
    /// The neutral texture already (the title's write of the slot gave it).
    Neutral,
    /// A texture not made from a record (a tiny copy, another view kept).
    Unmade,
    /// A view of another dimension, or of a buffer.
    OtherDimension,
    /// Another texture of its dimension not kept.
    OtherTexture,
}

static SHOWED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Counts what a title slot given the neutral texture showed before.
pub(crate) fn showed(what: Showed) {
    SHOWED[what as usize].fetch_add(1, Relaxed);
}

/// Title slots shown the neutral texture lately, and the frame: asked of the
/// marks at the next report.
static WATCHED: Mutex<Vec<(u32, u64)>> = Mutex::new(Vec::new());
const MOST_WATCHED: usize = 1 << 16;

fn watch(index: u32) {
    let mut w = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    if w.len() < MOST_WATCHED {
        w.push((index, crate::frame::current()));
    } else {
        COUNTS.neutral_unknown.fetch_add(1, Relaxed);
    }
}

/// The watched slots of frames at least `settle` before `now`: whether a
/// shader marked each since it went neutral.
fn ask_marks(now: u64, settle: u64) {
    let asked: Vec<(u32, u64)> = {
        let mut w = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
        let (old, young): (Vec<_>, Vec<_>) = w.drain(..).partition(|&(_, f)| f + settle <= now);
        *w = young;
        old
    };
    for (index, from) in asked {
        let counter = match crate::sampled::sampled_since(index, from) {
            Some(true) => &COUNTS.neutral_marked,
            Some(false) => &COUNTS.neutral_unmarked,
            None => &COUNTS.neutral_unknown,
        };
        counter.fetch_add(1, Relaxed);
    }
}

/// Every 600 frames (asked often, by the texture pass's flips): the report.
pub(crate) fn tick() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    let last = LAST.load(Relaxed);
    if frame < last + 600 || LAST.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    ask_marks(frame, 60);
    report();
}

fn sum(a: &[AtomicU64]) -> u64 {
    a.iter().map(|n| n.load(Relaxed)).sum()
}

fn report() {
    let c = &COUNTS;
    let each = |a: &[AtomicU64; SITES]| a.each_ref().map(|n| n.load(Relaxed));
    let no = c.no_tiny.each_ref().map(|n| n.load(Relaxed));
    let tiny = sum(&c.tiny);
    tracing::info!(
        "textures meanwhile (VICTORY_NO_NEUTRAL={}), since the start: texture slots written {} ({:?} by site: later, at once, shown after, new later, table), ready at once {}, (a) made after their upload in the reading draw's list {}, (b) tiny copies of the right texture {} ({:?}; {} made, {} found made), (c) kept what they showed {} ({:?}); neutral shown {} ({:?}; of title slots, what they showed: {:?} nothing, the neutral texture already, a texture not of a record, another dimension or a buffer, another texture), neutral shown and read by a draw {} (declared by its table) + {} (marked by a shader since, at most; {} not marked, {} the marks could not say); neutral as their texture was let go {} (not read); no tiny copy: {:?} (not a texture, dimension, layout, XOR, format, slices, too big, unmapped, zeros, not made); time: (a) {:.1} ms, (b) {:.1} ms, the longest (b) {} us",
        mode(),
        sum(&c.written),
        each(&c.written),
        sum(&c.ready),
        c.upload.load(Relaxed),
        tiny,
        each(&c.tiny),
        c.tiny_made.load(Relaxed),
        c.tiny_cached.load(Relaxed),
        sum(&c.kept),
        each(&c.kept),
        sum(&c.neutral),
        each(&c.neutral),
        SHOWED.each_ref().map(|n| n.load(Relaxed)),
        c.neutral_read.load(Relaxed),
        c.neutral_marked.load(Relaxed),
        c.neutral_unmarked.load(Relaxed),
        c.neutral_unknown.load(Relaxed),
        LET_GO.load(Relaxed),
        no,
        c.upload_ns.load(Relaxed) as f64 / 1e6,
        c.tiny_ns.load(Relaxed) as f64 / 1e6,
        c.tiny_most_ns.load(Relaxed) / 1000,
    );
}

/// Why no tiny copy could be made ([`tiny_view`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NoTiny {
    NotTexture,
    Dimension,
    Layout,
    Xor,
    Format,
    Slices,
    TooBig,
    Unmapped,
    Zeros,
    NotMade,
}

const NO_TINY: usize = 10;

/// The largest side of a tiny copy, in texels.
pub(crate) const TINY_TEXELS: u32 = 16;
/// The most array slices (cube faces) a tiny copy has.
pub(crate) const MOST_SLICES: u32 = 18;
/// The most title memory read for one: a single 2D texture reads only the
/// start of its memory (its smallest levels lie there), an array all of it.
const MOST_READ: u64 = 1 << 20;

/// The level of a `width` x `height` texture of `mips` levels a tiny copy is
/// made of: the largest whose sides are at most [`TINY_TEXELS`], else the
/// last.
pub(crate) fn tiny_level(width: u32, height: u32, mips: u32) -> u32 {
    let last = mips.max(1) - 1;
    (0..=last).find(|&l| (width >> l).max(1) <= TINY_TEXELS && (height >> l).max(1) <= TINY_TEXELS).unwrap_or(last)
}

/// SRV dimensions (the title's view words' second word).
const TEXTURE2D: u32 = 4;
const TEXTURE2D_ARRAY: u32 = 5;
const TEXTURECUBE: u32 = 9;
const TEXTURECUBE_ARRAY: u32 = 10;

/// The array slices of the texture a view of dimension `dimension` reads
/// (`first`, `count` from its words), of a texture of `slices`: the first
/// slice and how many the tiny copy holds, or why none.
pub(crate) fn tiny_slices(dimension: u32, first: u32, count: u32, slices: u32) -> Result<(u32, u32), NoTiny> {
    let (first, count) = match dimension {
        TEXTURE2D => (0, 1),
        TEXTURE2D_ARRAY => (first, count.min(slices.saturating_sub(first))),
        TEXTURECUBE => (0, 6),
        // (`first` a face, `count` cubes.)
        TEXTURECUBE_ARRAY => (first, count.saturating_mul(6).min(slices.saturating_sub(first))),
        _ => return Err(NoTiny::Dimension),
    };
    if count == 0 || first + count > slices {
        return Err(NoTiny::Slices);
    }
    if count > MOST_SLICES || (dimension == TEXTURECUBE_ARRAY && !count.is_multiple_of(6)) {
        return Err(NoTiny::Slices);
    }
    Ok((first, count))
}

/// A tiny copy made, by what it was made of: the title memory and its
/// description, the view's format and slices; and the digest of its bytes.
type Key = (u64, [u32; 4], u32, u32, u32);
static CACHE: Mutex<Option<std::collections::HashMap<Key, (ID3D12Resource, u64)>>> = Mutex::new(None);
static CACHE_ORDER: Mutex<std::collections::VecDeque<Key>> = Mutex::new(std::collections::VecDeque::new());
const CACHE_MOST: usize = 512;

/// The tiny copy of the texture `view` shows, its view written at `at`
/// ([`self`] (b)); the resource the slot keeps.
pub(crate) fn tiny_view(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Result<ID3D12Resource, NoTiny> {
    let began = std::time::Instant::now();
    let made = make_tiny(view, at);
    let ns = began.elapsed().as_nanos() as u64;
    COUNTS.tiny_ns.fetch_add(ns, Relaxed);
    COUNTS.tiny_most_ns.fetch_max(ns, Relaxed);
    if let Err(why) = made {
        COUNTS.no_tiny[why as usize].fetch_add(1, Relaxed);
    }
    made
}

fn make_tiny(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Result<ID3D12Resource, NoTiny> {
    let (this, words) = match view {
        View::Shader(r, Some(words)) => (*r as crate::object::This, *words),
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let this = crate::resource::texture_at(address, resource).ok_or(NoTiny::NotTexture)?;
            (this, desc[..10].try_into().map_err(|_| NoTiny::NotTexture)?)
        }
        _ => return Err(NoTiny::NotTexture),
    };
    let dimension = words[1];
    if !matches!(dimension, TEXTURE2D | TEXTURE2D_ARRAY | TEXTURECUBE | TEXTURECUBE_ARRAY) {
        return Err(NoTiny::Dimension);
    }
    let (memory, desc) = crate::resource::texture_memory(this).ok_or(NoTiny::NotTexture)?;
    let texture = crate::resource::texture_layout(&desc).ok_or(NoTiny::Layout)?;
    let [plane] = texture.planes.as_slice() else {
        return Err(NoTiny::Layout);
    };
    let layout = &plane.layout;
    if layout.desc.swizzle.xor() {
        return Err(NoTiny::Xor);
    }
    if layout.desc.samples != 1 || layout.thick || layout.desc.dimension != victory_formats::texture::Dimension::Tex2d {
        return Err(NoTiny::Layout);
    }
    let format = crate::resource::pc_format(words[0]);
    let element = (u64::from(layout.desc.element_bytes), u64::from(layout.desc.block));
    if format == 0 || format > 99 || crate::resource::element(format) != Some(element) {
        return Err(NoTiny::Format);
    }
    if crate::resource::DEPTH_FORMATS.iter().any(|&(typed, _)| typed == format) {
        return Err(NoTiny::Format);
    }
    // The view's slices: words 4.. after format, dimension, mapping, pad:
    // a 2D array's most detailed mip, mips, first slice, size; a cube
    // array's most detailed mip, mips, first face, cubes.
    let (first, count) = tiny_slices(dimension, words[6], words[7], layout.slices)?;
    let level = tiny_level(layout.desc.width, layout.desc.height, layout.desc.mips);
    let m = *layout.mips.get(level as usize).ok_or(NoTiny::Layout)?;
    let read = if layout.slices == 1 { layout.bytes_from(level) } else { layout.size };
    if read > MOST_READ {
        return Err(NoTiny::TooBig);
    }
    let read = read as usize;
    if crate::texture::mapped_bytes(memory, read) < read as u64 {
        return Err(NoTiny::Unmapped);
    }
    let mut tiled = vec![0u8; read];
    if !crate::host::read_into(memory, &mut tiled) {
        return Err(NoTiny::Unmapped);
    }
    let eb = layout.desc.element_bytes as usize;
    let row = m.width as usize * eb;
    let plane = row * m.height as usize;
    let mut linear = vec![0u8; plane * count as usize];
    for s in 0..count {
        let out = &mut linear[s as usize * plane..(s as usize + 1) * plane];
        layout.detile(&tiled, level, first + s, out, row, plane).map_err(|_| NoTiny::Layout)?;
    }
    drop(tiled);
    if linear.iter().all(|&b| b == 0) {
        // Not streamed in yet: black would pop as gray does.
        return Err(NoTiny::Zeros);
    }
    let digest = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        linear.hash(&mut h);
        h.finish()
    };
    let key: Key = (memory as u64, [layout.desc.width, layout.desc.height, layout.desc.mips, layout.slices], format, first, count);
    let width = m.width * layout.desc.block;
    let height = m.height * layout.desc.block;
    let srv = tiny_srv(dimension, format, words[2], count);
    let host = crate::host::host().ok_or(NoTiny::NotMade)?;
    let cached = {
        let cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        cache.as_ref().and_then(|c| c.get(&key)).filter(|(_, d)| *d == digest).map(|(t, _)| t.clone())
    };
    let tiny = match cached {
        Some(t) => {
            COUNTS.tiny_cached.fetch_add(1, Relaxed);
            t
        }
        None => {
            let t = cpu_texture(&host.device, width, height, count, format, &linear, row, plane).ok_or(NoTiny::NotMade)?;
            COUNTS.tiny_made.fetch_add(1, Relaxed);
            let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
            let cache = cache.get_or_insert_with(Default::default);
            if cache.insert(key, (t.clone(), digest)).is_none() {
                let mut order = CACHE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                order.push_back(key);
                while order.len() > CACHE_MOST {
                    if let Some(old) = order.pop_front() {
                        // (Slots that show it keep it alive.)
                        cache.remove(&old);
                    }
                }
            }
            t
        }
    };
    // SAFETY: a slot of our heap, a live texture of the view's format and
    // dimension.
    unsafe { host.device.CreateShaderResourceView(&tiny, Some(&srv), at) };
    Ok(tiny)
}

/// The view of a tiny copy of `count` slices for a title view of
/// `dimension`, `format` and component `mapping`.
pub(crate) fn tiny_srv(dimension: u32, format: u32, mapping: u32, count: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let (view_dimension, anonymous) = match dimension {
        TEXTURE2D => (
            D3D12_SRV_DIMENSION_TEXTURE2D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
        ),
        TEXTURE2D_ARRAY => (
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: count, ..Default::default() },
            },
        ),
        TEXTURECUBE => (
            D3D12_SRV_DIMENSION_TEXTURECUBE,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 { TextureCube: D3D12_TEXCUBE_SRV { MipLevels: 1, ..Default::default() } },
        ),
        _ => (
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV { MipLevels: 1, NumCubes: count / 6, ..Default::default() },
            },
        ),
    };
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT(format as i32),
        ViewDimension: view_dimension,
        Shader4ComponentMapping: if mapping == 0 { D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING } else { mapping },
        Anonymous: anonymous,
    }
}

/// A one-level texture of `count` slices in memory the CPU writes (a custom
/// heap: write-combined pages in the PC's memory), filled with `linear`
/// (`row` bytes a row of elements, `plane` a slice) before this returns:
/// nothing on the card has to run before a shader reads it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cpu_texture(
    device: &ID3D12Device,
    width: u32,
    height: u32,
    count: u32,
    format: u32,
    linear: &[u8],
    row: usize,
    plane: usize,
) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(width.max(1)),
        Height: height.max(1),
        DepthOrArraySize: u16::try_from(count.max(1)).ok()?,
        MipLevels: 1,
        Format: DXGI_FORMAT(format as i32),
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = placed(device, &heap, &desc);
    // SAFETY: plain creation; the texture is ours alone until it is
    // returned, written whole by the CPU under its mapping.
    unsafe {
        if made.is_none() {
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made)
                .ok()?;
        }
        let made = made?;
        let none = D3D12_RANGE { Begin: 0, End: 0 };
        for s in 0..count {
            let bytes = linear.get(s as usize * plane..(s as usize + 1) * plane)?;
            made.Map(s, Some(&none), None).ok()?;
            let written = made.WriteToSubresource(s, None, bytes.as_ptr().cast(), row as u32, plane as u32);
            made.Unmap(s, None);
            written.ok()?;
        }
        Some(made)
    }
}

/// Bytes of one heap tiny copies are placed in, one after the other
/// ([`placed`]).
const HEAP_BYTES: u64 = 4 << 20;

/// The heap tiny copies are placed in now, and the bytes of it taken.
static HEAP: Mutex<Option<(ID3D12Heap, u64)>> = Mutex::new(None);

/// A tiny copy placed at 4 KiB in a heap of CPU-written memory (a committed
/// texture takes 64 KiB and some hundred microseconds to make). Memory is
/// never placed twice: a full heap is let go, and goes when the last
/// texture placed in it does (each holds it). `None`: not so (too big for
/// the small alignment, or refused); made committed instead.
fn placed(device: &ID3D12Device, heap: &D3D12_HEAP_PROPERTIES, desc: &D3D12_RESOURCE_DESC) -> Option<ID3D12Resource> {
    let mut desc = *desc;
    desc.Alignment = u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT);
    // SAFETY: plain queries and creation.
    unsafe {
        let info = device.GetResourceAllocationInfo(0, &[desc]);
        if info.Alignment != desc.Alignment || info.SizeInBytes > 64 << 10 {
            return None;
        }
        let size = info.SizeInBytes.next_multiple_of(desc.Alignment);
        let mut held = HEAP.lock().unwrap_or_else(|e| e.into_inner());
        if held.as_ref().is_none_or(|(_, used)| used + size > HEAP_BYTES) {
            let mut made: Option<ID3D12Heap> = None;
            device
                .CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: HEAP_BYTES,
                        Properties: *heap,
                        Alignment: 0,
                        Flags: D3D12_HEAP_FLAG_DENY_BUFFERS | D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES,
                    },
                    &mut made,
                )
                .ok()?;
            *held = Some((made?, 0));
        }
        let (h, used) = held.as_ref()?;
        let (h, at): (ID3D12Heap, u64) = (h.clone(), *used);
        let mut made: Option<ID3D12Resource> = None;
        device.CreatePlacedResource(&h, at, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made).ok()?;
        if let Some((_, used)) = held.as_mut() {
            *used += size;
        }
        made
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_one_and_two_only() {
        assert_eq!(parse_mode(None), 0);
        assert_eq!(parse_mode(Some("0")), 0);
        assert_eq!(parse_mode(Some("1")), 1);
        assert_eq!(parse_mode(Some(" 2 ")), 2);
        assert_eq!(parse_mode(Some("yes")), 0);
    }

    fn facts(ready: bool, upload: bool, before: Before) -> Facts {
        Facts { ready, upload, before }
    }

    /// Off: as before (kept where `VICTORY_KEEP_SHOWN` keeps, else neutral),
    /// and no tiny copy is asked for.
    #[test]
    fn off_nothing_changes() {
        let never = || -> bool { panic!("no tiny copy while off") };
        assert_eq!(decide(0, facts(true, false, Before::Nothing), never), Way::Ready);
        assert_eq!(decide(0, facts(false, false, Before::Nothing), never), Way::Neutral);
        assert_eq!(decide(0, facts(false, false, Before::Other { kept: true }), never), Way::Kept);
        assert_eq!(decide(0, facts(false, false, Before::Other { kept: false }), never), Way::Neutral);
        assert_eq!(decide(0, facts(false, false, Before::Same), never), Way::Kept);
    }

    /// On, in the order (a), (b), (c); neutral only where none is possible.
    #[test]
    fn on_upload_then_tiny_then_kept() {
        for mode in [1, 2] {
            let never = || -> bool { panic!("no tiny copy needed") };
            assert_eq!(decide(mode, facts(true, true, Before::Nothing), never), Way::Ready);
            assert_eq!(decide(mode, facts(false, true, Before::Nothing), never), Way::Upload);
            assert_eq!(decide(mode, facts(false, true, Before::Other { kept: false }), never), Way::Upload);
            // Another view of the very texture beats both.
            assert_eq!(decide(mode, facts(false, true, Before::Same), never), Way::Kept);
            assert_eq!(decide(mode, facts(false, false, Before::Nothing), || true), Way::Tiny);
            assert_eq!(decide(mode, facts(false, false, Before::Nothing), || false), Way::Neutral);
            assert_eq!(decide(mode, facts(false, false, Before::Other { kept: false }), || true), Way::Tiny);
            assert_eq!(decide(mode, facts(false, false, Before::Other { kept: false }), || false), Way::Kept);
        }
        // A texture `VICTORY_KEEP_SHOWN` keeps: kept at 1, the right one's
        // tiny copy at 2 (kept if there is none).
        assert_eq!(decide(1, facts(false, false, Before::Other { kept: true }), || panic!()), Way::Kept);
        assert_eq!(decide(2, facts(false, false, Before::Other { kept: true }), || true), Way::Tiny);
        assert_eq!(decide(2, facts(false, false, Before::Other { kept: true }), || false), Way::Kept);
    }

    /// Neutral is the answer only for a slot that showed nothing it could
    /// keep, whose tiny copy cannot be made, and no draw uploads ahead.
    #[test]
    fn neutral_only_when_nothing_else() {
        for mode in [1, 2] {
            for ready in [false, true] {
                for upload in [false, true] {
                    for before in [Before::Nothing, Before::Same, Before::Other { kept: false }, Before::Other { kept: true }] {
                        for tiny in [false, true] {
                            let way = decide(mode, facts(ready, upload, before), || tiny);
                            let neutral = !ready && !upload && before == Before::Nothing && !tiny;
                            assert_eq!(way == Way::Neutral, neutral, "{mode} {ready} {upload} {before:?} {tiny}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_tiny_level_is_at_most_sixteen_a_side() {
        assert_eq!(tiny_level(1024, 1024, 11), 6);
        assert_eq!(tiny_level(1024, 512, 11), 6);
        assert_eq!(tiny_level(16, 16, 5), 0);
        assert_eq!(tiny_level(2048, 64, 12), 7);
        // A chain cut short: its last level.
        assert_eq!(tiny_level(1024, 1024, 3), 2);
        assert_eq!(tiny_level(1, 1, 0), 0);
    }

    #[test]
    fn tiny_slices_by_dimension() {
        assert_eq!(tiny_slices(TEXTURE2D, 3, 7, 1), Ok((0, 1)));
        assert_eq!(tiny_slices(TEXTURE2D_ARRAY, 2, 3, 8), Ok((2, 3)));
        assert_eq!(tiny_slices(TEXTURE2D_ARRAY, 0, u32::MAX, 4), Ok((0, 4)));
        assert_eq!(tiny_slices(TEXTURE2D_ARRAY, 0, 64, 64), Err(NoTiny::Slices));
        assert_eq!(tiny_slices(TEXTURECUBE, 0, 0, 6), Ok((0, 6)));
        assert_eq!(tiny_slices(TEXTURECUBE, 0, 0, 1), Err(NoTiny::Slices));
        assert_eq!(tiny_slices(TEXTURECUBE_ARRAY, 6, 2, 18), Ok((6, 12)));
        assert_eq!(tiny_slices(TEXTURECUBE_ARRAY, 0, 4, 24), Err(NoTiny::Slices));
        assert_eq!(tiny_slices(8, 0, 1, 1), Err(NoTiny::Dimension));
    }

    /// On the card `VICTORY_ADAPTER` names (never the RTX 5070): a texture
    /// in CPU-written memory holds its bytes as soon as it is made, without
    /// anything run on the card, and a copy on the card reads them back.
    /// Also says what one costs to make.
    #[test]
    fn a_cpu_written_texture_reads_back_its_bytes() {
        use crate::host::transition;
        let Some(host) = crate::pagebuf::test_card() else {
            return;
        };
        let device = &host.device;
        // A 4x4 BC1 block and an 8x8 RGBA8 texture of 2 slices.
        let block: Vec<u8> = (0..8u8).map(|b| b.wrapping_mul(37).wrapping_add(1)).collect();
        let rgba: Vec<u8> = (0..8 * 8 * 4 * 2).map(|i| (i * 7 + 3) as u8).collect();
        let began = std::time::Instant::now();
        let n = 200;
        for _ in 0..n {
            let t = cpu_texture(device, 4, 4, 1, DXGI_FORMAT_BC1_UNORM.0 as u32, &block, 8, 8);
            assert!(t.is_some(), "a BC1 texture in CPU-written memory");
        }
        eprintln!("a 4x4 BC1 texture in CPU-written memory, made and written: {:.1} us each", began.elapsed().as_secs_f64() * 1e6 / n as f64);
        for (width, count, format, bytes, row, plane) in [
            (4u32, 1u32, DXGI_FORMAT_BC1_UNORM, &block, 8usize, 8usize),
            (8, 2, DXGI_FORMAT_R8G8B8A8_UNORM, &rgba, 32, 256),
        ] {
            let t = cpu_texture(device, width, width, count, format.0 as u32, bytes, row, plane).expect("made");
            // The bytes back through a copy on the card.
            let back = host.read_back_buffer(64 * 1024).expect("read-back memory");
            let list = host.new_list().expect("a list");
            let rows = if format == DXGI_FORMAT_BC1_UNORM { width / 4 } else { width };
            // SAFETY: an open list, live resources.
            unsafe {
                list.list.ResourceBarrier(&[transition(&t, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                for s in 0..count {
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&back),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                Offset: u64::from(s) * 4096,
                                Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: width, Height: width, Depth: 1, RowPitch: 256 },
                            },
                        },
                    };
                    let from = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&t),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: s },
                    };
                    list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                }
                list.list.ResourceBarrier(&[transition(&t, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
                list.list.Close().expect("close");
            }
            host.execute_sync_internal(&list);
            // SAFETY: a plain query.
            unsafe { device.GetDeviceRemovedReason().expect("the device is there") };
            // SAFETY: the read-back buffer's mapping; its list has run.
            unsafe {
                let mut mapped = std::ptr::null_mut();
                back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 64 * 1024 }), Some(&mut mapped)).expect("map");
                let got = std::slice::from_raw_parts(mapped.cast::<u8>(), 64 * 1024);
                for s in 0..count as usize {
                    for r in 0..rows as usize {
                        let want = &bytes[s * plane + r * row..s * plane + (r + 1) * row];
                        let at = s * 4096 + r * 256;
                        assert_eq!(&got[at..at + row], want, "format {} slice {s} row {r}", format.0);
                    }
                }
                back.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            }
        }
    }
}
