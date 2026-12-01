//! Physical-page aliasing for transient render targets, depth buffers, and UAV
//! textures (`VICTORY_ALIAS_TARGETS=1`).
//!
//! Xbox Series X fits all transient render-graph targets (G-buffers, shadow
//! maps, compute scratch UAVs) inside a single 710 MiB physical page pool
//! (`XMemAllocatePhysicalPages` + `XMemMapPhysicalPages`), aliasing non-overlapping
//! pass lifetimes onto the same 64 KiB physical pages across distinct VAs.
//!
//! Without aliasing, each transient VA allocates an independent host
//! `CreateCommittedResource`, inflating 710 MiB to 1.5–3.1 GiB of local VRAM.
//! On D3D12 Heap Tier 2 + Tiled Resources Tier 2+ GPUs (all modern NVIDIA GPUs),
//! this module backs aliased transient targets with `CreateReservedResource`
//! mapped 1:1 onto lazy 16 MiB Tier-2 `ID3D12Heap` chunks indexed by the title's
//! physical `(section, page_index)`, matching console VRAM usage while emitting
//! D3D12 aliasing barriers on write transitions.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::Host;

/// Standard D3D12 tiled-resource tile size (matches Xbox 64 KiB physical pages).
const TILE_BYTES: u64 = 64 << 10;
/// Tiles per lazy heap chunk (16 MiB).
const CHUNK_TILES: u32 = 256;
const CHUNK_BYTES: u64 = CHUNK_TILES as u64 * TILE_BYTES;
/// Overflow tiles per private chunk (4 MiB) for minor PC vs console pitch padding.
const OVERFLOW_CHUNK_TILES: u32 = 64;
const MAX_OVERFLOW_TILES: usize = 32;
/// Ignore giant streaming pools (> 2 GiB); only alias transient target pools.
const MAX_SECTION_BYTES: u64 = 2 << 30;

/// Stats: aliased textures created, virtual bytes saved (sum of their nominal sizes),
/// physical heap bytes allocated, overflow tiles used, fallback count.
static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const ST_COUNT: usize = 0;
const ST_VIRTUAL: usize = 1;
const ST_PHYSICAL: usize = 2;
const ST_OVERFLOW: usize = 3;
const ST_FALLBACK: usize = 4;

/// `VICTORY_ALIAS_TARGETS`: 0 off (the default: mode 1 left block
/// artifacts), 1 the first aliasing as it was, 2 the strict mode
/// ([`strict`]).
pub(crate) fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_ALIAS_TARGETS").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

/// Whether physical-page transient RT aliasing is enabled (off by default:
/// it left block artifacts; `VICTORY_ALIAS_TARGETS=1` or `=2` turns it on).
pub(crate) fn on() -> bool {
    mode() != 0
}

/// `VICTORY_ALIAS_TARGETS=2`, what mode 1 lacked against D3D12's rules for
/// reserved resources whose tiles another resource used:
/// - every activation (the first write of a resource, or a write after
///   another resource wrote or used any of its tiles) is an aliasing
///   barrier followed by `DiscardResource`, recorded after the barriers of
///   the batch it belongs to (D3D12: a render target or depth texture must
///   be cleared, discarded or copied to whole after its tiles were another
///   resource's; mode 1 only put the barrier, and its compression metadata
///   was the other resource's);
/// - a resource read first in a list and written later is checked for
///   activation too (mode 1 checked only lists whose first use was a write,
///   and left such a write without any barrier);
/// - only pages the title's texture holds whole are shared: the 64 KiB
///   page its first byte lies in, if it starts inside a page, and the page
///   its last byte lies in, if it ends inside one, hold another texture's
///   bytes too on the console; on the host a tile is all or nothing, so
///   those get a tile of their own;
/// - textures refused: a texture whose pages repeat (a tile of the host
///   texture would alias another of its own), one whose tiles the mapping
///   plan does not cover exactly once (planes, packed tails), a depth
///   texture the title also writes through unordered access (its colour
///   twin is copied into it when the list closes, after later passes may
///   have taken its tiles);
/// - the heaps stay alive as long as a texture is mapped onto them (mode 1
///   let them go when the title let its section go);
/// - a texture read back to title memory when the list closes is not read
///   if another texture wrote its tiles after it in the list.
pub(crate) fn strict() -> bool {
    mode() == 2
}

/// `VICTORY_ALIAS_CHECK`: 0 off; `1` checks one aliased texture in
/// [`CHECK_SAMPLE`]; `all` every one. A use of a checked texture whose
/// tiles another texture wrote since it was last written is a warning
/// naming both ([`conflict`]).
pub(crate) fn check() -> u64 {
    static CHECK: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CHECK.get_or_init(|| match std::env::var("VICTORY_ALIAS_CHECK").as_deref() {
        Ok("1") => CHECK_SAMPLE,
        Ok("all") => 1,
        _ => 0,
    })
}

/// One aliased texture in this many is checked with `VICTORY_ALIAS_CHECK=1`.
const CHECK_SAMPLE: u64 = 4;

/// Whether the texture of `serial` is one [`check`] checks.
pub(crate) fn checked(serial: u64) -> bool {
    let every = check();
    every != 0 && serial.is_multiple_of(every)
}

/// Why a texture got no aliased tiles: counted, and said every 600 frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// Multisampled, a buffer, a 1D texture, or a volume without tier 3.
    Shape,
    /// Its memory is not a view of a section, or no page of it is shown twice.
    NotShared,
    /// The section is too large or empty.
    Section,
    /// `CreateReservedResource` or `GetResourceTiling` failed.
    Create,
    /// Needs more tiles of its own than [`MAX_OVERFLOW_TILES`].
    Overflow,
    /// A page shows up twice inside it (mode 2).
    RepeatedPage,
    /// The mapping plan does not cover every tile exactly once (mode 2).
    Coverage,
    /// A depth texture with a colour twin (mode 2).
    DepthTwin,
    /// Its range lies inside one page shared at both ends (mode 2).
    Boundary,
    /// No heap chunk or no tile mapping.
    Heap,
}

const REFUSALS: usize = 10;
const REFUSAL_NAMES: [&str; REFUSALS] = [
    "shape",
    "not-shared",
    "section",
    "create",
    "overflow",
    "repeated-page",
    "coverage",
    "depth-twin",
    "boundary",
    "heap",
];
static REFUSED: [AtomicU64; REFUSALS] = [const { AtomicU64::new(0) }; REFUSALS];

/// Counts a texture that got no aliased tiles.
pub(crate) fn refuse(why: Refusal) {
    REFUSED[why as usize].fetch_add(1, Ordering::Relaxed);
}

/// Activations, by where they were recorded, and what followed them.
static EVENTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const EV_IN_LIST: usize = 0;
const EV_PRELUDE: usize = 1;
const EV_DISCARDS: usize = 2;
const EV_NO_INIT: usize = 3;
const EV_LATE_SKIPPED: usize = 4;
const EV_CONFLICTS: usize = 5;
const EV_BOUNDARY_TILES: usize = 6;
/// Aliased textures alive and the bytes their host layouts span.
static ALIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Physical local VRAM bytes currently held by aliased RT heap chunks.
pub(crate) fn allocated_bytes() -> u64 {
    STATS[ST_PHYSICAL].load(Ordering::Relaxed)
}

/// Hardware support: `(heap_tier_2, tiled_tier)`.
fn tiers(device: &ID3D12Device) -> (bool, i32) {
    static TIERS: std::sync::OnceLock<(bool, i32)> = std::sync::OnceLock::new();
    *TIERS.get_or_init(|| {
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: plain capability query into struct of matching size.
        let ok = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut opts).cast(),
                std::mem::size_of_val(&opts) as u32,
            )
        }
        .is_ok();
        let heap2 = ok && opts.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0;
        let tiled = if ok { opts.TiledResourcesTier.0 } else { 0 };
        tracing::info!(
            enabled = on(),
            heap_tier = opts.ResourceHeapTier.0,
            tiled_tier = tiled,
            supported = heap2 && tiled >= D3D12_TILED_RESOURCES_TIER_2.0,
            "physical-page transient RT aliasing (VICTORY_ALIAS_TARGETS=0: off)"
        );
        (heap2, tiled)
    })
}

struct HeapChunk {
    heap: ID3D12Heap,
}

// SAFETY: `ID3D12Heap` is free-threaded in D3D12.
unsafe impl Send for HeapChunk {}

struct OverflowSlots {
    chunks: usize,
    next_tile: u32,
    free: Vec<(usize, u32)>,
}

impl OverflowSlots {
    fn new() -> Self {
        Self { chunks: 0, next_tile: OVERFLOW_CHUNK_TILES, free: Vec::new() }
    }

    fn pop_free(&mut self) -> Option<(usize, u32)> {
        self.free.pop()
    }

    fn needs_chunk(&self) -> bool {
        self.next_tile >= OVERFLOW_CHUNK_TILES
    }

    fn push_chunk(&mut self) {
        self.chunks += 1;
        self.next_tile = 0;
    }

    fn take_fresh(&mut self) -> (usize, u32) {
        let tile = self.next_tile;
        self.next_tile += 1;
        (self.chunks - 1, tile)
    }

    fn release(&mut self, tiles: &mut Vec<(usize, u32)>) {
        self.free.append(tiles);
    }
}

struct OverflowPool {
    heaps: Vec<ID3D12Heap>,
    slots: OverflowSlots,
}

// SAFETY: `ID3D12Heap` is free-threaded in D3D12.
unsafe impl Send for OverflowPool {}

/// RAII lease of overflow tiles from [`OverflowPool`]. Returned to the pool's
/// free list when the owning `HostTexture` drops (after GPU fence retirement)
/// or if [`try_create`] fails before constructing a `HostTexture`.
/// In mode 2 it also holds the heap chunks the texture's tiles are mapped
/// onto, so a section the title lets go does not free a heap a texture
/// (and the lists that still name it) uses.
pub(crate) struct OverflowLease(Vec<(usize, u32)>, Vec<ID3D12Heap>);

// SAFETY: `ID3D12Heap` is free-threaded in D3D12; the tiles are plain numbers.
unsafe impl Send for OverflowLease {}
// SAFETY: as above; nothing is reached through a shared reference.
unsafe impl Sync for OverflowLease {}

impl Drop for OverflowLease {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            release_overflow_tiles(&mut self.0);
        }
    }
}

/// D3D12 states that write into an aliased render target, depth buffer, or UAV:
/// `RENDER_TARGET | UNORDERED_ACCESS | DEPTH_WRITE | COPY_DEST | RESOLVE_DEST`.
pub(crate) const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x400 | 0x1000;

/// Physical pages mapped into an aliased reserved texture, sorted and
/// coalesced into disjoint `(start_page, count)` runs inside `section`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AliasFootprint {
    pub(crate) section: usize,
    pub(crate) ranges: Vec<(u32, u32)>,
    /// The bytes the host texture's tiles span (shared and its own).
    pub(crate) host_bytes: u64,
}

impl AliasFootprint {
    pub(crate) fn new(section: usize, pages: &[u32]) -> Self {
        let mut sorted = pages.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        Self { section, ranges: coalesce_runs(&sorted), host_bytes: 0 }
    }

    /// Every page of it, in order.
    fn pages(&self) -> impl Iterator<Item = u32> + '_ {
        self.ranges.iter().flat_map(|&(s, c)| s..s.saturating_add(c))
    }
}

/// Process-wide physical-page write ownership table across command-list
/// submissions. Maps each physical `(section, page)` to the `HostTexture::serial`
/// of the last aliased resource written there (`0` = never written).
#[derive(Default)]
pub(crate) struct OwnerTable {
    sections: HashMap<usize, Vec<u64>>,
}

impl OwnerTable {
    /// Whether writing `serial` over `fp` overlaps any page currently owned by
    /// a different aliased resource.
    pub(crate) fn needs_barrier(&self, fp: &AliasFootprint, serial: u64) -> bool {
        let Some(owners) = self.sections.get(&fp.section) else {
            return false;
        };
        for &(start, count) in &fp.ranges {
            let lo = start as usize;
            let hi = lo.saturating_add(count as usize).min(owners.len());
            if lo < hi && owners[lo..hi].iter().any(|&o| o != 0 && o != serial) {
                return true;
            }
        }
        false
    }

    /// Marks every page of `fp` as currently owned by `serial`.
    pub(crate) fn set_owner(&mut self, fp: &AliasFootprint, serial: u64) {
        let max_end = fp
            .ranges
            .iter()
            .map(|&(s, c)| (s as usize).saturating_add(c as usize))
            .max()
            .unwrap_or(0);
        if max_end == 0 {
            return;
        }
        let owners = self.sections.entry(fp.section).or_default();
        if owners.len() < max_end {
            owners.resize(max_end, 0);
        }
        for &(start, count) in &fp.ranges {
            let lo = start as usize;
            let hi = lo.saturating_add(count as usize);
            owners[lo..hi].fill(serial);
        }
    }

    /// Mode 2: whether writing `serial` over `fp` is an activation: some page
    /// of it was last written by another resource, or never written (its
    /// tiles hold whatever a texture that lived there left, or nothing a
    /// render target or depth texture may start from).
    pub(crate) fn needs_activation(&self, fp: &AliasFootprint, serial: u64) -> bool {
        let Some(owners) = self.sections.get(&fp.section) else {
            return !fp.ranges.is_empty();
        };
        fp.pages().any(|p| owners.get(p as usize).is_none_or(|&o| o != serial))
    }

    /// The last writer of `page` of `section` (0: never written).
    pub(crate) fn owner(&self, section: usize, page: u32) -> u64 {
        self.sections.get(&section).and_then(|o| o.get(page as usize)).copied().unwrap_or(0)
    }

    /// Drops all ownership records for a freed physical section.
    pub(crate) fn section_gone(&mut self, section: usize) {
        self.sections.remove(&section);
    }
}

/// One half-open physical page interval `[start, end)` touched inside a single
/// command list, tracking the last aliased resource that touched those pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    section: usize,
    start: u32,
    end: u32,
    serial: u64,
}

struct FirstWrite<T> {
    serial: u64,
    footprint: AliasFootprint,
    handle: T,
    /// Whether the list writes it (mode 2 also keeps first uses that read).
    wrote: bool,
}

struct FinalWrite {
    serial: u64,
    footprint: AliasFootprint,
}

/// Per-command-list tracker for aliased transient RTs.
///
/// Tracks physical-page touches during command-list recording so that:
/// - Read-only uses never emit an aliasing barrier (emitting one before a read
///   invalidates render-target/depth metadata and contents under D3D12).
/// - Repeated writes to the same resource with no intervening write/touch by a
///   different alias emit no spurious aliasing barrier.
/// - Intra-list handoffs (another alias touched overlapping pages earlier in the
///   same list, followed by a write to this resource) emit an aliasing barrier
///   immediately inside the list rather than in the prelude.
/// - Cross-list handoffs (this list's first touch of those pages is a write) are
///   checked against the global [`OwnerTable`] at submission time in the prelude.
pub(crate) struct ListAliasTracker<T = std::sync::Arc<crate::resource::HostTexture>> {
    touched: Vec<Span>,
    /// As `touched`, for writes only: the last writer of each page.
    written: Vec<Span>,
    prelude_candidates: Vec<FirstWrite<T>>,
    writes: Vec<FinalWrite>,
    /// Mode 2 ([`strict`]).
    strict: bool,
}

impl<T> Default for ListAliasTracker<T> {
    fn default() -> Self {
        Self::new(false)
    }
}

impl<T> ListAliasTracker<T> {
    /// An empty tracker; `strict`: mode 2's rules ([`strict`]).
    pub(crate) fn new(strict: bool) -> Self {
        Self {
            touched: Vec::new(),
            written: Vec::new(),
            prelude_candidates: Vec::new(),
            writes: Vec::new(),
            strict,
        }
    }
}

impl<T: Clone> ListAliasTracker<T> {
    pub(crate) fn clear(&mut self) {
        self.touched.clear();
        self.written.clear();
        self.prelude_candidates.clear();
        self.writes.clear();
    }

    /// The resource that wrote any page of `fp` last in this list, if that
    /// is not `serial`.
    pub(crate) fn written_by_other(&self, serial: u64, fp: &AliasFootprint) -> Option<u64> {
        self.local_writer_conflict(serial, fp, |_| None)
    }

    /// Page by page of `fp`: the last writer in this list, else `global`'s
    /// answer; the first that is neither `serial` nor 0.
    fn local_writer_conflict(
        &self,
        serial: u64,
        fp: &AliasFootprint,
        mut global: impl FnMut(u32) -> Option<u64>,
    ) -> Option<u64> {
        for page in fp.pages() {
            let local = self
                .written
                .iter()
                .find(|s| s.section == fp.section && s.start <= page && page < s.end)
                .map(|s| s.serial);
            let writer = match local {
                Some(w) => Some(w),
                None => global(page),
            };
            if let Some(w) = writer
                && w != 0
                && w != serial
            {
                return Some(w);
            }
        }
        None
    }

    pub(crate) fn has_writes(&self) -> bool {
        !self.writes.is_empty() || !self.prelude_candidates.is_empty()
    }

    /// Records a state transition of aliased resource `(serial, handle)` covering
    /// `fp` to `wanted_state`. Returns `true` if the caller must emit an
    /// intra-list `D3D12_RESOURCE_BARRIER_TYPE_ALIASING` for `handle` right now.
    pub(crate) fn record_touch(
        &mut self,
        serial: u64,
        handle: &T,
        fp: &AliasFootprint,
        wanted_state: u32,
    ) -> bool {
        let is_write = wanted_state & WRITE_STATES != 0;
        let (mut had_other, mut had_same) = (false, false);
        for &(start, count) in &fp.ranges {
            if count == 0 {
                continue;
            }
            let end = start.saturating_add(count);
            for s in &self.touched {
                if s.section < fp.section {
                    continue;
                }
                if s.section > fp.section || s.start >= end {
                    break;
                }
                if s.end > start {
                    if s.serial == serial {
                        had_same = true;
                    } else {
                        had_other = true;
                    }
                }
            }
        }
        for &(start, count) in &fp.ranges {
            insert_range(&mut self.touched, fp.section, start, start.saturating_add(count), serial);
            if is_write {
                insert_range(&mut self.written, fp.section, start, start.saturating_add(count), serial);
            }
        }
        if self.strict {
            if is_write {
                if self.writes.last().is_none_or(|w| w.serial != serial) {
                    self.writes.push(FinalWrite { serial, footprint: fp.clone() });
                }
            }
            if !had_same && !had_other {
                // Its first use in the list, read or write: the prelude
                // activates it if the list writes it and another resource
                // was the last to write any of its pages.
                self.prelude_candidates.push(FirstWrite {
                    serial,
                    footprint: fp.clone(),
                    handle: handle.clone(),
                    wrote: is_write,
                });
            } else if is_write
                && !had_other
                && let Some(c) = self.prelude_candidates.iter_mut().rev().find(|c| c.serial == serial)
            {
                c.wrote = true;
            }
            return is_write && had_other;
        }
        if !is_write {
            return false;
        }
        if self.writes.last().is_none_or(|w| w.serial != serial) {
            self.writes.push(FinalWrite { serial, footprint: fp.clone() });
        }
        if had_other {
            return true;
        }
        if !had_same {
            self.prelude_candidates.push(FirstWrite {
                serial,
                footprint: fp.clone(),
                handle: handle.clone(),
                wrote: true,
            });
        }
        false
    }

    /// Resolves which `prelude_candidates` need a prelude aliasing barrier against
    /// `owners`, then updates `owners` with every write recorded in this list.
    pub(crate) fn resolve_prelude(&self, owners: &mut OwnerTable) -> Vec<T> {
        let mut need = Vec::new();
        for cand in &self.prelude_candidates {
            let needed = if self.strict {
                cand.wrote && owners.needs_activation(&cand.footprint, cand.serial)
            } else {
                owners.needs_barrier(&cand.footprint, cand.serial)
            };
            if needed {
                need.push(cand.handle.clone());
            }
        }
        for w in &self.writes {
            owners.set_owner(&w.footprint, w.serial);
        }
        need
    }
}

fn insert_range(spans: &mut Vec<Span>, section: usize, start: u32, end: u32, serial: u64) {
    if start >= end {
        return;
    }
    let mut out = Vec::with_capacity(spans.len() + 2);
    let mut inserted = false;
    for &s in spans.iter() {
        if s.section < section || (s.section == section && s.end <= start) {
            out.push(s);
            continue;
        }
        if !inserted && (s.section > section || s.start >= end) {
            out.push(Span { section, start, end, serial });
            inserted = true;
        }
        if s.section > section || s.start >= end {
            out.push(s);
            continue;
        }
        if s.start < start {
            out.push(Span { section, start: s.start, end: start, serial: s.serial });
        }
        if !inserted {
            out.push(Span { section, start, end, serial });
            inserted = true;
        }
        if s.end > end {
            out.push(Span { section, start: end, end: s.end, serial: s.serial });
        }
    }
    if !inserted {
        out.push(Span { section, start, end, serial });
    }
    spans.clear();
    for s in out {
        match spans.last_mut() {
            Some(last)
                if last.section == s.section && last.end == s.start && last.serial == s.serial =>
            {
                last.end = s.end;
            }
            _ => spans.push(s),
        }
    }
}

/// Builds a `D3D12_RESOURCE_BARRIER_TYPE_ALIASING` (`NULL -> texture`) whose
/// borrowed pointer stays valid for the lifetime of `texture`.
pub(crate) fn aliasing_barrier(texture: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: std::mem::ManuallyDrop::new(None),
                // SAFETY: borrowed pointer held alive by the caller's list states.
                pResourceAfter: unsafe { std::mem::transmute_copy(texture) },
            }),
        },
    }
}

/// Resolves prelude aliasing barriers for a submitted command list and updates
/// global physical-page write ownership. Takes no lock when the list recorded
/// no writes to aliased textures.
pub(crate) fn resolve_prelude(
    tracker: &ListAliasTracker,
) -> Vec<std::sync::Arc<crate::resource::HostTexture>> {
    if !tracker.has_writes() {
        return Vec::new();
    }
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    tracker.resolve_prelude(&mut st.owners)
}

/// [`check`]: the resource other than `serial` whose writes `fp`'s tiles
/// hold now, by this list's own writes so far and, for pages it did not
/// write, the writes of the lists submitted before it. A use of `serial`
/// then reads (or keeps) another resource's bytes: two resources the layer
/// uses at once share a tile.
pub(crate) fn conflict<T: Clone>(tracker: &ListAliasTracker<T>, serial: u64, fp: &AliasFootprint) -> Option<u64> {
    let st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    tracker.local_writer_conflict(serial, fp, |page| Some(st.owners.owner(fp.section, page)))
}

/// What each checked aliased texture is, by serial, for the warnings
/// ([`check`] only).
static DESCRIPTIONS: std::sync::LazyLock<Mutex<HashMap<u64, String>>> = std::sync::LazyLock::new(Default::default);

/// A new aliased host texture: counted alive, and described if checked.
pub(crate) fn made(serial: u64, fp: &AliasFootprint, describe: impl FnOnce() -> String) {
    ALIVE[0].fetch_add(1, Ordering::Relaxed);
    ALIVE[1].fetch_add(fp.host_bytes, Ordering::Relaxed);
    if check() != 0 {
        let text = format!(
            "{} (serial {serial}, section {:#x}, pages {:?}, host {} KiB)",
            describe(),
            fp.section,
            &fp.ranges[..fp.ranges.len().min(8)],
            fp.host_bytes >> 10
        );
        DESCRIPTIONS.lock().unwrap_or_else(|e| e.into_inner()).insert(serial, text);
    }
}

/// An aliased host texture let go (after the lists that named it ran).
pub(crate) fn dropped(serial: u64, fp: &AliasFootprint) {
    ALIVE[0].fetch_sub(1, Ordering::Relaxed);
    ALIVE[1].fetch_sub(fp.host_bytes, Ordering::Relaxed);
    if check() != 0 {
        DESCRIPTIONS.lock().unwrap_or_else(|e| e.into_inner()).remove(&serial);
    }
}

/// Says (once a pair, at most 256 lines) that `what` of texture `serial`
/// found its tiles holding texture `other`'s writes.
pub(crate) fn warn_conflict(what: &str, serial: u64, other: u64) {
    EVENTS[EV_CONFLICTS].fetch_add(1, Ordering::Relaxed);
    static SAID: std::sync::LazyLock<Mutex<std::collections::HashSet<(u64, u64)>>> =
        std::sync::LazyLock::new(Default::default);
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() >= 256 || !said.insert((serial, other)) {
        return;
    }
    drop(said);
    let descriptions = DESCRIPTIONS.lock().unwrap_or_else(|e| e.into_inner());
    let name = |s: u64| descriptions.get(&s).cloned().unwrap_or_else(|| format!("serial {s} (not described: unchecked or gone)"));
    tracing::warn!(
        mode = mode(),
        "alias check: {what} of {} while its tiles hold what {} wrote since: two textures in use at once share a tile",
        name(serial),
        name(other)
    );
}

/// The state `DiscardResource` needs a texture of host resource `flags` in
/// on a direct list: render target, else depth write, else unordered
/// access; `None` if it has none of those flags.
pub(crate) fn discard_state(flags: u32) -> Option<u32> {
    if flags & 0x1 != 0 {
        Some(0x4)
    } else if flags & 0x2 != 0 {
        Some(0x10)
    } else if flags & 0x4 != 0 {
        Some(0x8)
    } else {
        None
    }
}

/// The barriers and discard of an activation ([`strict`]): `texture` (host
/// resource `flags`) is in `state` in `list` (a direct list) and is left
/// there. `prelude`: counted as a prelude activation, else as one in the
/// list.
///
/// # Safety
/// `list` is open and direct; `texture` is live and in `state` in it.
pub(crate) unsafe fn record_activation(
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    flags: u32,
    state: u32,
    prelude: bool,
) {
    EVENTS[if prelude { EV_PRELUDE } else { EV_IN_LIST }].fetch_add(1, Ordering::Relaxed);
    let host_state = |s: u32| D3D12_RESOURCE_STATES(s as i32);
    let mut first = vec![aliasing_barrier(texture)];
    let Some(discard) = discard_state(flags) else {
        EVENTS[EV_NO_INIT].fetch_add(1, Ordering::Relaxed);
        // SAFETY: the caller's.
        unsafe { crate::barstat::rb(list, &first) };
        return;
    };
    if discard != state {
        first.push(crate::host::transition(texture, host_state(state), host_state(discard)));
    }
    // SAFETY: the caller's: an open direct list, a live texture in `state`,
    // moved to the state the discard needs and back.
    unsafe {
        crate::barstat::rb(list, &first);
        list.DiscardResource(texture, None);
        if discard != state {
            crate::barstat::rb(list, &[crate::host::transition(texture, host_state(discard), host_state(state))]);
        }
    }
    EVENTS[EV_DISCARDS].fetch_add(1, Ordering::Relaxed);
}

/// Mode 2: a texture read back to title memory as the list closes whose
/// tiles another texture wrote after it in the list is not read: counted.
pub(crate) fn late_read_skipped() {
    EVENTS[EV_LATE_SKIPPED].fetch_add(1, Ordering::Relaxed);
}

/// Every 600 frames, with aliasing on: the aliased textures alive, the
/// bytes they save, and the activations and refusals since the last report.
pub(crate) fn report(frame: u64) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let last = LAST.load(Ordering::Relaxed);
    if !on() || frame < last.saturating_add(600) || LAST.compare_exchange(last, frame, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    if last == 0 {
        // The first call only notes where the count of frames starts.
        return;
    }
    let take = |a: &AtomicU64| a.swap(0, Ordering::Relaxed);
    let virt = ALIVE[1].load(Ordering::Relaxed);
    let phys = STATS[ST_PHYSICAL].load(Ordering::Relaxed);
    let refusals: Vec<String> = REFUSAL_NAMES
        .iter()
        .zip(&REFUSED)
        .filter_map(|(name, n)| {
            let n = take(n);
            (n > 0).then(|| format!("{name} {n}"))
        })
        .collect();
    tracing::info!(
        mode = mode(),
        frame,
        aliased = ALIVE[0].load(Ordering::Relaxed),
        host_mb = virt >> 20,
        heaps_mb = phys >> 20,
        saved_mb = virt.saturating_sub(phys) >> 20,
        activations_in_list = take(&EVENTS[EV_IN_LIST]),
        activations_prelude = take(&EVENTS[EV_PRELUDE]),
        discards = take(&EVENTS[EV_DISCARDS]),
        without_init = take(&EVENTS[EV_NO_INIT]),
        late_reads_skipped = take(&EVENTS[EV_LATE_SKIPPED]),
        conflicts = take(&EVENTS[EV_CONFLICTS]),
        boundary_tiles = take(&EVENTS[EV_BOUNDARY_TILES]),
        "aliased targets, last 600 frames; refused: {}",
        if refusals.is_empty() { "none".to_owned() } else { refusals.join(", ") }
    );
}

/// Mode 2: of `pages` (the title's 64 KiB pages of `address..address +
/// bytes`, the first holding `address`), those the texture holds whole:
/// the first is left out if the texture starts inside it, the last if it
/// ends inside it (the console keeps another texture's bytes in the rest
/// of such a page; a host tile is all of it). Refused if a page repeats
/// (two tiles of one texture on one page) or none is left.
pub(crate) fn whole_pages(address: usize, bytes: u64, pages: &[u32]) -> Result<Vec<u32>, Refusal> {
    let mut sorted = pages.to_vec();
    sorted.sort_unstable();
    if sorted.windows(2).any(|w| w[0] == w[1]) {
        return Err(Refusal::RepeatedPage);
    }
    let mut out = pages.to_vec();
    let end = (address as u64).saturating_add(bytes);
    if !end.is_multiple_of(TILE_BYTES) {
        out.pop();
    }
    if !(address as u64).is_multiple_of(TILE_BYTES) && !out.is_empty() {
        out.remove(0);
    }
    if out.is_empty() {
        return Err(Refusal::Boundary);
    }
    Ok(out)
}

/// Mode 2: whether `plans` (`(start_tile, count)` runs) cover every tile
/// of `total` exactly once. A tile left out stays unmapped (writes lost,
/// reads zero: a second plane, a packed tail placed wrongly); a tile twice
/// is mapped twice.
pub(crate) fn covers_exactly(total: usize, plans: &[(usize, usize)]) -> bool {
    let mut seen = vec![false; total];
    for &(start, count) in plans {
        let Some(end) = start.checked_add(count).filter(|&e| e <= total) else {
            return false;
        };
        for s in &mut seen[start..end] {
            if std::mem::replace(s, true) {
                return false;
            }
        }
    }
    seen.iter().all(|&s| s)
}

#[derive(Default)]
struct State {
    /// `section_handle -> (chunk_idx -> 16 MiB Tier-2 ID3D12Heap)`.
    sections: HashMap<usize, HashMap<u32, HeapChunk>>,
    overflow: Option<OverflowPool>,
    owners: OwnerTable,
}

static STATE: std::sync::LazyLock<Mutex<State>> = std::sync::LazyLock::new(Default::default);

/// Releases all heap chunks backing `section` when the title frees it.
pub(crate) fn section_gone(section: usize) {
    let removed = {
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        st.owners.section_gone(section);
        st.sections.remove(&section)
    };
    if let Some(chunks) = removed {
        let bytes = chunks.len() as u64 * CHUNK_BYTES;
        STATS[ST_PHYSICAL].fetch_sub(bytes, Ordering::Relaxed);
        drop(chunks);
    }
}

fn create_tier2_heap(device: &ID3D12Device, size: u64) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        // Tier 2: allows Color RT, Depth-Stencil, UAV, and SRV textures to alias
        // the exact same 64 KiB physical tiles.
        Flags: D3D12_HEAP_FLAG_NONE | crate::host::not_resident(),
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain heap creation.
    if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, size_mb = size >> 20, "alias_rt: failed to create Tier-2 heap chunk");
        return None;
    }
    let heap = heap?;
    crate::cardledger::heap(&heap, crate::cardledger::Kind::AliasHeap);
    // Render targets only: kept on the card before textures when it is full.
    crate::host::prioritise_target_heap(device, &heap);
    if let Err(e) = crate::host::resident(device, &heap).and_then(|()| crate::host::mapped(device)) {
        tracing::warn!(error = %e, "alias_rt: heap chunk failed residency");
        return None;
    }
    crate::host::name(&heap, || format!("aliased RT physical chunk ({} MiB)", size >> 20));
    Some(heap)
}

/// Ensures every chunk needed by `pages` exists and returns `(chunk_idx -> ID3D12Heap)`.
fn ensure_chunks(
    device: &ID3D12Device,
    section: usize,
    pages: &[u32],
) -> Option<HashMap<u32, ID3D12Heap>> {
    let mut needed: Vec<u32> = pages.iter().map(|&p| p / CHUNK_TILES).collect();
    needed.sort_unstable();
    needed.dedup();
    let mut out = HashMap::with_capacity(needed.len());
    let mut missing = Vec::new();
    {
        let st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(sec) = st.sections.get(&section) {
            for &c in &needed {
                if let Some(chunk) = sec.get(&c) {
                    out.insert(c, chunk.heap.clone());
                } else {
                    missing.push(c);
                }
            }
        } else {
            missing = needed;
        }
    }
    if missing.is_empty() {
        return Some(out);
    }
    // Create missing heaps outside the lock so residency waits don't block other threads.
    let mut created = Vec::with_capacity(missing.len());
    for c in missing {
        let heap = create_tier2_heap(device, CHUNK_BYTES)?;
        created.push((c, heap));
    }
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let sec = st.sections.entry(section).or_default();
    let mut added_bytes = 0u64;
    for (c, heap) in created {
        if let Some(existing) = sec.get(&c) {
            out.insert(c, existing.heap.clone());
        } else {
            out.insert(c, heap.clone());
            sec.insert(c, HeapChunk { heap });
            added_bytes += CHUNK_BYTES;
        }
    }
    drop(st);
    if added_bytes > 0 {
        STATS[ST_PHYSICAL].fetch_add(added_bytes, Ordering::Relaxed);
    }
    Some(out)
}

fn release_overflow_tiles(tiles: &mut Vec<(usize, u32)>) {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pool) = st.overflow.as_mut() {
        let count = tiles.len() as u64;
        pool.slots.release(tiles);
        STATS[ST_OVERFLOW].fetch_sub(count, Ordering::Relaxed);
    }
}

/// Allocates `count` non-aliased overflow tiles (for minor NVIDIA vs console pitch padding),
/// reusing freed tiles from dropped aliased RTs before growing a new 4 MiB Tier-2 heap.
fn take_overflow_tiles(device: &ID3D12Device, count: usize) -> Option<(Vec<(usize, ID3D12Heap, u32)>, OverflowLease)> {
    if count == 0 {
        return Some((Vec::new(), OverflowLease(Vec::new(), Vec::new())));
    }
    let mut out = Vec::with_capacity(count);
    let mut leased = Vec::with_capacity(count);
    {
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let pool = st.overflow.get_or_insert_with(|| OverflowPool {
            heaps: Vec::new(),
            slots: OverflowSlots::new(),
        });
        for _ in 0..count {
            let (heap_idx, tile) = if let Some(reused) = pool.slots.pop_free() {
                reused
            } else {
                if pool.slots.needs_chunk() {
                    let Some(heap) = create_tier2_heap(device, u64::from(OVERFLOW_CHUNK_TILES) * TILE_BYTES) else {
                        pool.slots.release(&mut leased);
                        return None;
                    };
                    STATS[ST_PHYSICAL].fetch_add(u64::from(OVERFLOW_CHUNK_TILES) * TILE_BYTES, Ordering::Relaxed);
                    pool.heaps.push(heap);
                    pool.slots.push_chunk();
                }
                pool.slots.take_fresh()
            };
            let heap = pool.heaps[heap_idx].clone();
            out.push((heap_idx, heap, tile));
            leased.push((heap_idx, tile));
        }
    }
    STATS[ST_OVERFLOW].fetch_add(count as u64, Ordering::Relaxed);
    Some((out, OverflowLease(leased, Vec::new())))
}

#[derive(Clone)]
struct TileTarget {
    heap_key: usize,
    heap: ID3D12Heap,
    tile: u32,
}

/// Coalesces consecutive tile indices inside a single heap into `(start_tile, count)` runs.
fn coalesce_runs(tiles: &[u32]) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &t in tiles {
        match runs.last_mut() {
            Some(last) if last.0 + last.1 == t => last.1 += 1,
            _ => runs.push((t, 1)),
        }
    }
    runs
}

/// Attempts to create a reserved D3D12 texture backed by the exact physical-page
/// heap tiles aliased by `address..address+xbox_bytes`. Returns `None` to fall
/// back cleanly to `CreateCommittedResource`.
pub(crate) fn try_create(
    host: &Host,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    clear: Option<&D3D12_CLEAR_VALUE>,
    address: usize,
    xbox_bytes: u64,
) -> Option<(ID3D12Resource, AliasFootprint, OverflowLease)> {
    if !on() || address == 0 || xbox_bytes < TILE_BYTES {
        return None;
    }
    if desc.SampleDesc.Count > 1 {
        refuse(Refusal::Shape);
        return None;
    }
    let (heap2, tiled_tier) = tiers(&host.device);
    if !heap2 || tiled_tier < D3D12_TILED_RESOURCES_TIER_2.0 {
        return None;
    }
    match desc.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => {}
        D3D12_RESOURCE_DIMENSION_TEXTURE3D if tiled_tier >= D3D12_TILED_RESOURCES_TIER_3.0 => {}
        _ => {
            refuse(Refusal::Shape);
            return None;
        }
    }
    let Some((section, section_bytes, pages)) = crate::inplace::aliased_section_pages(address, xbox_bytes as usize) else {
        refuse(Refusal::NotShared);
        return None;
    };
    if section_bytes == 0 || section_bytes > MAX_SECTION_BYTES || pages.is_empty() {
        refuse(Refusal::Section);
        return None;
    }
    let all_pages = pages.len();
    let pages = if strict() {
        match whole_pages(address, xbox_bytes, &pages) {
            Ok(p) => p,
            Err(why) => {
                refuse(why);
                return None;
            }
        }
    } else {
        pages
    };
    let mut d = *desc;
    d.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    d.Alignment = 0;
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: plain reserved resource creation with valid description and optional clear value.
    let made = unsafe {
        host.device.CreateReservedResource(
            &d,
            state,
            clear.map(|c| c as *const D3D12_CLEAR_VALUE),
            &mut texture,
        )
    };
    if made.is_err() {
        STATS[ST_FALLBACK].fetch_add(1, Ordering::Relaxed);
        refuse(Refusal::Create);
        return None;
    }
    let texture = texture?;

    // Query subresource tile layout.
    let subresource_count = u32::from(d.MipLevels.max(1))
        * if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize.max(1)) };
    let mut total_tiles = 0u32;
    let mut packed = D3D12_PACKED_MIP_INFO::default();
    let mut tile_shape = D3D12_TILE_SHAPE::default();
    let mut num_sub = subresource_count;
    let mut tilings = vec![D3D12_SUBRESOURCE_TILING::default(); subresource_count as usize];
    // SAFETY: valid live reserved texture and properly sized output slice.
    unsafe {
        host.device.GetResourceTiling(
            &texture,
            Some(&mut total_tiles),
            Some(&mut packed),
            Some(&mut tile_shape),
            Some(&mut num_sub),
            0,
            tilings.as_mut_ptr(),
        );
    }
    if total_tiles == 0 {
        STATS[ST_FALLBACK].fetch_add(1, Ordering::Relaxed);
        refuse(Refusal::Create);
        return None;
    }
    let total = total_tiles as usize;
    let overflow_needed = total.saturating_sub(pages.len());
    if overflow_needed > MAX_OVERFLOW_TILES {
        STATS[ST_FALLBACK].fetch_add(1, Ordering::Relaxed);
        refuse(Refusal::Overflow);
        tracing::debug!(
            total_tiles,
            xbox_pages = pages.len(),
            width = d.Width,
            height = d.Height,
            format = d.Format.0,
            "alias_rt: tile count exceeds xbox pages by >32, falling back to committed"
        );
        return None;
    }
    // Build per-subresource tile mapping commands (standard mips + optional packed tail).
    struct SubPlan {
        subresource: u32,
        w: u32,
        h: u32,
        packed: bool,
        start_tile: usize,
        count: usize,
    }
    let mut plans: Vec<SubPlan> = Vec::new();
    let mut cursor = 0usize;
    let mips = u32::from(d.MipLevels.max(1));
    let slices = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize.max(1)) };
    let std_mips = u32::from(packed.NumStandardMips);
    for slice in 0..slices {
        for mip in 0..std_mips.min(mips) {
            let sub = slice * mips + mip;
            let t = tilings.get(sub as usize)?;
            let cnt = (t.WidthInTiles * u32::from(t.HeightInTiles) * u32::from(t.DepthInTiles)) as usize;
            if cnt > 0 && t.StartTileIndexInOverallResource != D3D12_PACKED_TILE {
                let start = t.StartTileIndexInOverallResource as usize;
                if start + cnt > total {
                    refuse(Refusal::Coverage);
                    return None;
                }
                plans.push(SubPlan {
                    subresource: sub,
                    w: t.WidthInTiles.max(1),
                    h: u32::from(t.HeightInTiles).max(1),
                    packed: false,
                    start_tile: start,
                    count: cnt,
                });
                cursor = cursor.max(start + cnt);
            }
        }
        if packed.NumTilesForPackedMips > 0 && std_mips < mips {
            let sub = slice * mips + std_mips;
            let cnt = packed.NumTilesForPackedMips as usize;
            // For arrayed textures, each slice's packed tail sits right after its standard mips.
            let start = if slices == 1 {
                packed.StartTileIndexInOverallResource as usize
            } else {
                cursor
            };
            if start + cnt > total {
                refuse(Refusal::Coverage);
                return None;
            }
            plans.push(SubPlan {
                subresource: sub,
                w: cnt as u32,
                h: 1,
                packed: true,
                start_tile: start,
                count: cnt,
            });
            cursor = cursor.max(start + cnt);
        }
    }
    if plans.is_empty() {
        refuse(Refusal::Coverage);
        return None;
    }
    if strict() {
        let runs: Vec<(usize, usize)> = plans.iter().map(|p| (p.start_tile, p.count)).collect();
        if !covers_exactly(total, &runs) {
            refuse(Refusal::Coverage);
            tracing::debug!(
                total_tiles,
                planes_or_tail = ?runs,
                format = d.Format.0,
                "alias_rt: the mapping plan does not cover every tile once, committed instead"
            );
            return None;
        }
    }

    let Some(chunks) = ensure_chunks(&host.device, section, &pages[..total.min(pages.len())]) else {
        refuse(Refusal::Heap);
        return None;
    };
    let Some((overflow, mut overflow_lease)) = take_overflow_tiles(&host.device, overflow_needed) else {
        refuse(Refusal::Heap);
        return None;
    };
    let mut targets: Vec<TileTarget> = Vec::with_capacity(total);
    for &p in &pages[..total.min(pages.len())] {
        let c = p / CHUNK_TILES;
        let Some(h) = chunks.get(&c) else {
            refuse(Refusal::Heap);
            return None;
        };
        targets.push(TileTarget { heap_key: c as usize, heap: h.clone(), tile: p % CHUNK_TILES });
    }
    for (heap_idx, h, tile) in overflow {
        let key = usize::MAX - heap_idx - 1;
        targets.push(TileTarget { heap_key: key, heap: h, tile });
    }
    if strict() {
        // The heaps live while the texture is mapped onto them.
        let mut keys: Vec<usize> = Vec::new();
        for t in &targets {
            if !keys.contains(&t.heap_key) {
                keys.push(t.heap_key);
                overflow_lease.1.push(t.heap.clone());
            }
        }
        let shared_left_out = all_pages.saturating_sub(pages.len()) as u64;
        if shared_left_out > 0 {
            EVENTS[EV_BOUNDARY_TILES].fetch_add(shared_left_out, Ordering::Relaxed);
        }
    }

    // Execute UpdateTileMappings synchronously on the dedicated COPY queue so
    // page-table entries are committed before any recording/direct queue touches `texture`.
    let mapped = crate::host::with_copy_queue_sync(&host.device, |queue| {
        for plan in &plans {
            let mut off = 0usize;
            while off < plan.count {
                let first = &targets[plan.start_tile + off];
                let key = first.heap_key;
                let mut span = 1usize;
                while off + span < plan.count && targets[plan.start_tile + off + span].heap_key == key {
                    span += 1;
                }
                let tile_indices: Vec<u32> = (0..span).map(|k| targets[plan.start_tile + off + k].tile).collect();
                let runs = coalesce_runs(&tile_indices);
                let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; runs.len()];
                let starts: Vec<u32> = runs.iter().map(|r| r.0).collect();
                let counts: Vec<u32> = runs.iter().map(|r| r.1).collect();
                let (x, y, z) = if plan.packed {
                    (off as u32, 0, 0)
                } else {
                    let o = off as u32;
                    let wh = plan.w * plan.h;
                    (o % plan.w, (o / plan.w) % plan.h, o / wh)
                };
                let coord = D3D12_TILED_RESOURCE_COORDINATE {
                    X: x,
                    Y: y,
                    Z: z,
                    Subresource: plan.subresource,
                };
                let region = D3D12_TILE_REGION_SIZE {
                    NumTiles: span as u32,
                    UseBox: false.into(),
                    ..Default::default()
                };
                // SAFETY: live reserved texture, live Tier-2 heap chunk, valid coordinate and runs summing to `span`.
                unsafe {
                    queue.UpdateTileMappings(
                        &texture,
                        1,
                        Some(&raw const coord),
                        Some(&raw const region),
                        &first.heap,
                        runs.len() as u32,
                        Some(flags.as_ptr()),
                        Some(starts.as_ptr()),
                        Some(counts.as_ptr()),
                        D3D12_TILE_MAPPING_FLAG_NONE,
                    );
                }
                off += span;
            }
        }
    });
    if let Err(e) = mapped {
        tracing::warn!(error = %e, "alias_rt: UpdateTileMappings failed, falling back to committed");
        STATS[ST_FALLBACK].fetch_add(1, Ordering::Relaxed);
        refuse(Refusal::Heap);
        return None;
    }

    let n = STATS[ST_COUNT].fetch_add(1, Ordering::Relaxed) + 1;
    let virt = STATS[ST_VIRTUAL].fetch_add(u64::from(total_tiles) * TILE_BYTES, Ordering::Relaxed)
        + u64::from(total_tiles) * TILE_BYTES;
    let phys = STATS[ST_PHYSICAL].load(Ordering::Relaxed);
    if n == 1 || n.is_power_of_two() || n.is_multiple_of(50) {
        tracing::info!(
            aliased_rts = n,
            virtual_mb = virt >> 20,
            physical_mb = phys >> 20,
            saved_mb = virt.saturating_sub(phys) >> 20,
            overflow_tiles = STATS[ST_OVERFLOW].load(Ordering::Relaxed),
            fallbacks = STATS[ST_FALLBACK].load(Ordering::Relaxed),
            "physical-page transient RT aliasing active"
        );
    }
    let mut footprint = AliasFootprint::new(section, &pages[..total.min(pages.len())]);
    footprint.host_bytes = u64::from(total_tiles) * TILE_BYTES;
    Some((texture, footprint, overflow_lease))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RTV: u32 = 0x4;
    const UAV: u32 = 0x8;
    const SRV: u32 = 0x80;
    const COPY_SRC: u32 = 0x800;

    #[test]
    fn overflow_slots_recycle_released_tiles_without_growing_chunks() {
        let mut slots = OverflowSlots::new();
        let mut batch = Vec::new();
        for _ in 0..8 {
            if let Some(reused) = slots.pop_free() {
                batch.push(reused);
            } else {
                if slots.needs_chunk() {
                    slots.push_chunk();
                }
                batch.push(slots.take_fresh());
            }
        }
        assert_eq!(slots.chunks, 1);
        assert_eq!(slots.next_tile, 8);
        slots.release(&mut batch);
        assert!(batch.is_empty());

        // Allocating 8 tiles again across many cycles reuses the freed tiles and never allocates a 2nd chunk.
        for _ in 0..100 {
            let mut next = Vec::new();
            for _ in 0..8 {
                next.push(slots.pop_free().expect("reused tile"));
            }
            assert_eq!(slots.chunks, 1);
            assert_eq!(slots.next_tile, 8);
            slots.release(&mut next);
        }
    }

    #[test]
    fn coalesce_runs_merges_contiguous_tile_ranges() {
        assert_eq!(coalesce_runs(&[]), vec![]);
        assert_eq!(coalesce_runs(&[5]), vec![(5, 1)]);
        assert_eq!(coalesce_runs(&[0, 1, 2, 10, 11, 3, 4]), vec![(0, 3), (10, 2), (3, 2)]);
        assert_eq!(coalesce_runs(&[7, 7, 8]), vec![(7, 1), (7, 2)]);
    }

    #[test]
    fn read_only_list_emits_no_aliasing_barrier() {
        let mut owners = OwnerTable::default();
        let fp = AliasFootprint::new(1, &[0, 1, 2, 3]);

        // List 1 writes resource A.
        let mut list1 = ListAliasTracker::<u64>::default();
        assert!(!list1.record_touch(10, &10, &fp, RTV));
        assert!(list1.resolve_prelude(&mut owners).is_empty());

        // List 2 only reads resource A (SRV / COPY_SOURCE): must emit zero
        // intra-list or prelude aliasing barriers so A's data/metadata stay intact.
        let mut list2 = ListAliasTracker::<u64>::default();
        assert!(!list2.record_touch(10, &10, &fp, SRV));
        assert!(!list2.record_touch(10, &10, &fp, COPY_SRC));
        assert!(!list2.has_writes());
        assert!(list2.resolve_prelude(&mut owners).is_empty());
    }

    #[test]
    fn same_resource_rmw_emits_no_spurious_aliasing_barrier() {
        let mut owners = OwnerTable::default();
        let fp = AliasFootprint::new(1, &[4, 5, 6, 7]);

        // Intra-list RTV -> SRV -> RTV on the same resource A.
        let mut list1 = ListAliasTracker::<u64>::default();
        assert!(!list1.record_touch(10, &10, &fp, RTV));
        assert!(!list1.record_touch(10, &10, &fp, SRV));
        assert!(!list1.record_touch(10, &10, &fp, RTV));
        assert!(list1.resolve_prelude(&mut owners).is_empty());

        // Cross-list second write to the same resource A with no other alias in between.
        let mut list2 = ListAliasTracker::<u64>::default();
        assert!(!list2.record_touch(10, &10, &fp, RTV));
        assert!(list2.resolve_prelude(&mut owners).is_empty());
    }

    #[test]
    fn cross_list_and_partial_overlap_handoffs_emit_prelude_barrier() {
        let mut owners = OwnerTable::default();
        let fp_a = AliasFootprint::new(1, &[0, 1, 2, 3]);
        let fp_b = AliasFootprint::new(1, &[2, 3, 4, 5]); // partial overlap with A
        let fp_c = AliasFootprint::new(1, &[6, 7]); // disjoint from A and B

        let mut list1 = ListAliasTracker::<u64>::default();
        assert!(!list1.record_touch(1, &1, &fp_a, RTV));
        assert!(list1.resolve_prelude(&mut owners).is_empty());

        // B overlaps pages 2..4 of A -> prelude barrier required for B; C is disjoint -> none.
        let mut list2 = ListAliasTracker::<u64>::default();
        assert!(!list2.record_touch(2, &2, &fp_b, UAV));
        assert!(!list2.record_touch(3, &3, &fp_c, RTV));
        assert_eq!(list2.resolve_prelude(&mut owners), vec![2]);

        // Now B owns 2..6 while A still owns 0..2; re-writing A overlaps 2..4 -> barrier for A.
        let mut list3 = ListAliasTracker::<u64>::default();
        assert!(!list3.record_touch(1, &1, &fp_a, RTV));
        assert_eq!(list3.resolve_prelude(&mut owners), vec![1]);

        // Freeing the section clears ownership.
        owners.section_gone(1);
        let mut list4 = ListAliasTracker::<u64>::default();
        assert!(!list4.record_touch(2, &2, &fp_b, RTV));
        assert!(list4.resolve_prelude(&mut owners).is_empty());
    }

    #[test]
    fn intra_list_read_then_alias_write_defers_barrier_past_read() {
        let mut owners = OwnerTable::default();
        let fp = AliasFootprint::new(7, &[10, 11]);

        // List 1 writes A.
        let mut list1 = ListAliasTracker::<u64>::default();
        assert!(!list1.record_touch(100, &100, &fp, RTV));
        assert!(list1.resolve_prelude(&mut owners).is_empty());

        // List 2 first reads A, then writes B on the same pages, then writes B again.
        // B must get an intra-list aliasing barrier AFTER A's read (not in prelude,
        // which would invalidate A before List 2 reads it), and B's second write needs none.
        let mut list2 = ListAliasTracker::<u64>::default();
        assert!(!list2.record_touch(100, &100, &fp, SRV));
        assert!(list2.record_touch(200, &200, &fp, RTV));
        assert!(!list2.record_touch(200, &200, &fp, SRV));
        assert!(!list2.record_touch(200, &200, &fp, RTV));
        assert!(list2.resolve_prelude(&mut owners).is_empty());

        // Subsequent List 3 writing A sees B as global owner -> prelude barrier for A.
        let mut list3 = ListAliasTracker::<u64>::default();
        assert!(!list3.record_touch(100, &100, &fp, RTV));
        assert_eq!(list3.resolve_prelude(&mut owners), vec![100]);

        // Reset clears per-list state cleanly.
        list2.clear();
        assert!(!list2.has_writes());
        assert!(!list2.record_touch(200, &200, &fp, SRV));
    }

    #[test]
    fn aliased_rt_read_after_write_and_handoff_on_d3d12() {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

        let mut dev: Option<ID3D12Device> = None;
        // SAFETY: probe default D3D12 adapter; skip gracefully if unavailable.
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev) }.is_err() {
            return;
        }
        let Some(device) = dev else { return };
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: plain feature query.
        if unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut opts).cast(),
                std::mem::size_of_val(&opts) as u32,
            )
        }
        .is_err()
            || opts.ResourceHeapTier.0 < D3D12_RESOURCE_HEAP_TIER_2.0
            || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
        {
            return;
        }

        // SAFETY: self-contained synthetic D3D12 test exercising two reserved
        // 64x64 RGBA8 render targets aliased to the same 64 KiB Tier-2 heap tile.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("direct queue");
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("allocator");
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .expect("command list");
            list.Close().expect("initial close");
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            let event = CreateEventW(None, false, false, None).expect("event");
            let mut fence_val = 0u64;

            let mut heap: Option<ID3D12Heap> = None;
            device
                .CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: TILE_BYTES,
                        Properties: D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        Flags: D3D12_HEAP_FLAG_NONE,
                        ..Default::default()
                    },
                    &mut heap,
                )
                .expect("tier-2 heap");
            let heap = heap.expect("heap");

            let rt_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let make_rt = |init_state| -> ID3D12Resource {
                let mut r: Option<ID3D12Resource> = None;
                device
                    .CreateReservedResource(&rt_desc, init_state, None, &mut r)
                    .expect("reserved RT");
                let r = r.expect("reserved RT");
                let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
                let region = D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() };
                let flag = D3D12_TILE_RANGE_FLAG_NONE;
                let start = 0u32;
                let count = 1u32;
                queue.UpdateTileMappings(
                    &r,
                    1,
                    Some(&raw const coord),
                    Some(&raw const region),
                    &heap,
                    1,
                    Some(&raw const flag),
                    Some(&raw const start),
                    Some(&raw const count),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
                r
            };
            let rt_a = make_rt(D3D12_RESOURCE_STATE_RENDER_TARGET);
            let rt_b = make_rt(D3D12_RESOURCE_STATE_RENDER_TARGET);

            let rtv_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 2,
                    ..Default::default()
                })
                .expect("rtv heap");
            let inc = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
            let rtv_a = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            let rtv_b = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_a.ptr + inc as usize };
            device.CreateRenderTargetView(&rt_a, None, rtv_a);
            device.CreateRenderTargetView(&rt_b, None, rtv_b);

            let mut rb: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256 * 64 * 2,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb,
                )
                .expect("readback buffer");
            let rb = rb.expect("readback");

            let mut run = |f: &dyn Fn(&ID3D12GraphicsCommandList)| {
                alloc.Reset().expect("alloc reset");
                list.Reset(&alloc, None).expect("list reset");
                f(&list);
                list.Close().expect("list close");
                let cmd: ID3D12CommandList = windows::core::Interface::cast(&list).expect("cast");
                queue.ExecuteCommandLists(&[Some(cmd)]);
                fence_val += 1;
                queue.Signal(&fence, fence_val).expect("signal");
                if fence.GetCompletedValue() < fence_val {
                    fence.SetEventOnCompletion(fence_val, event).expect("event");
                    WaitForSingleObject(event, INFINITE);
                }
            };
            let copy_rt = |cmd: &ID3D12GraphicsCommandList, src: &ID3D12Resource, dst_off: u64| {
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(rb.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: dst_off,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: 64,
                                Height: 64,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(src.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                cmd.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
                let _ = std::mem::ManuallyDrop::into_inner(dst_loc.pResource);
                let _ = std::mem::ManuallyDrop::into_inner(src_loc.pResource);
            };
            let trans = |r: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        // SAFETY: borrowed pointer live for the duration of `ResourceBarrier`.
                        pResource: std::mem::transmute_copy(r),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
            };
            let read_pixel = |off: usize| -> [u8; 4] {
                let mut ptr = std::ptr::null_mut();
                rb.Map(0, None, Some(&mut ptr)).expect("map");
                let px = *(ptr.cast::<u8>().add(off) as *const [u8; 4]);
                rb.Unmap(0, None);
                px
            };
            let assert_px = |got: [u8; 4], exp: [u8; 4], label: &str| {
                for i in 0..4 {
                    assert!(
                        got[i].abs_diff(exp[i]) <= 1,
                        "{label}: got {got:?}, expected {exp:?}"
                    );
                }
            };

            let fp = AliasFootprint::new(1, &[0]);
            let mut owners = OwnerTable::default();

            // List 1: clear RT A and transition to COPY_SOURCE.
            let mut t1 = ListAliasTracker::<usize>::default();
            assert!(!t1.record_touch(1, &0, &fp, RTV));
            assert!(!t1.record_touch(1, &0, &fp, COPY_SRC));
            assert!(t1.resolve_prelude(&mut owners).is_empty());
            run(&|cmd| {
                cmd.ClearRenderTargetView(rtv_a, &[0.25, 0.5, 0.75, 1.0], None);
                let b = trans(&rt_a, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
                cmd.ResourceBarrier(&[b]);
            });

            // List 2: read-only copy from RT A -> zero aliasing barriers, exact pixels preserved.
            let mut t2 = ListAliasTracker::<usize>::default();
            assert!(!t2.record_touch(1, &0, &fp, COPY_SRC));
            assert!(t2.resolve_prelude(&mut owners).is_empty());
            run(&|cmd| copy_rt(cmd, &rt_a, 0));
            assert_px(read_pixel(0), [64, 128, 191, 255], "list 2 readback of RT A");

            // List 3: cross-list handoff to RT B -> prelude aliasing barrier emitted for RT B.
            let mut t3 = ListAliasTracker::<usize>::default();
            assert!(!t3.record_touch(2, &1, &fp, RTV));
            assert!(!t3.record_touch(2, &1, &fp, COPY_SRC));
            assert_eq!(t3.resolve_prelude(&mut owners), vec![1]);
            run(&|cmd| {
                cmd.ResourceBarrier(&[aliasing_barrier(&rt_b)]);
                cmd.ClearRenderTargetView(rtv_b, &[0.75, 0.25, 0.5, 1.0], None);
                let b = trans(&rt_b, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
                cmd.ResourceBarrier(&[b]);
            });

            // List 4: read-only copy from RT B -> zero aliasing barriers, exact pixels preserved.
            let mut t4 = ListAliasTracker::<usize>::default();
            assert!(!t4.record_touch(2, &1, &fp, COPY_SRC));
            assert!(t4.resolve_prelude(&mut owners).is_empty());
            run(&|cmd| copy_rt(cmd, &rt_b, 0));
            assert_px(read_pixel(0), [191, 64, 128, 255], "list 4 readback of RT B");

            // List 5: intra-list read(RT B) followed by write(RT A) on the same tile.
            // Prelude must be empty (preserving RT B for the read), while the write to RT A
            // emits an intra-list aliasing barrier right after RT B's read.
            let mut t5 = ListAliasTracker::<usize>::default();
            assert!(!t5.record_touch(2, &1, &fp, COPY_SRC));
            assert!(t5.record_touch(1, &0, &fp, RTV));
            assert!(!t5.record_touch(1, &0, &fp, COPY_SRC));
            assert!(t5.resolve_prelude(&mut owners).is_empty());
            run(&|cmd| {
                copy_rt(cmd, &rt_b, 0);
                cmd.ResourceBarrier(&[aliasing_barrier(&rt_a)]);
                let b1 = trans(&rt_a, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
                cmd.ResourceBarrier(&[b1]);
                cmd.ClearRenderTargetView(rtv_a, &[0.1, 0.9, 0.2, 1.0], None);
                let b2 = trans(&rt_a, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
                cmd.ResourceBarrier(&[b2]);
                copy_rt(cmd, &rt_a, 256 * 64);
            });
            assert_px(read_pixel(0), [191, 64, 128, 255], "list 5 RT B read before handoff");
            assert_px(read_pixel(256 * 64), [26, 230, 51, 255], "list 5 RT A write after handoff");

            let _ = CloseHandle(event);
        }
    }
}

#[cfg(test)]
mod strict_tests {
    use super::*;

    const RTV: u32 = 0x4;
    const SRV: u32 = 0x80;

    #[test]
    fn mode1_leaves_a_write_after_a_first_read_without_any_barrier() {
        // The mode 1 gap: B read first in a list (stale), then written, after
        // A owned the pages: no intra-list barrier and no prelude barrier.
        let mut owners = OwnerTable::default();
        let fp = AliasFootprint::new(1, &[0, 1]);
        let mut l1 = ListAliasTracker::<u64>::new(false);
        assert!(!l1.record_touch(1, &1, &fp, RTV));
        l1.resolve_prelude(&mut owners);
        let mut l2 = ListAliasTracker::<u64>::new(false);
        assert!(!l2.record_touch(2, &2, &fp, SRV));
        assert!(!l2.record_touch(2, &2, &fp, RTV));
        assert!(l2.resolve_prelude(&mut owners).is_empty(), "mode 1 emits nothing here");
        // Mode 2 activates B in the prelude.
        let mut owners = OwnerTable::default();
        let mut l1 = ListAliasTracker::<u64>::new(true);
        assert!(!l1.record_touch(1, &1, &fp, RTV));
        assert_eq!(l1.resolve_prelude(&mut owners), vec![1], "first write on never-written pages");
        let mut l2 = ListAliasTracker::<u64>::new(true);
        assert!(!l2.record_touch(2, &2, &fp, SRV));
        assert!(!l2.record_touch(2, &2, &fp, RTV));
        assert_eq!(l2.resolve_prelude(&mut owners), vec![2]);
    }

    #[test]
    fn strict_activates_once_per_takeover_and_never_for_reads_only() {
        let mut owners = OwnerTable::default();
        let a = AliasFootprint::new(3, &[4, 5, 6]);
        let b = AliasFootprint::new(3, &[6, 7]);
        let mut l1 = ListAliasTracker::<u64>::new(true);
        assert!(!l1.record_touch(10, &10, &a, RTV));
        assert_eq!(l1.resolve_prelude(&mut owners), vec![10]);
        // A again: it owns all its pages, no activation.
        let mut l2 = ListAliasTracker::<u64>::new(true);
        assert!(!l2.record_touch(10, &10, &a, RTV));
        assert!(l2.resolve_prelude(&mut owners).is_empty());
        // B only read: nothing.
        let mut l3 = ListAliasTracker::<u64>::new(true);
        assert!(!l3.record_touch(20, &20, &b, SRV));
        assert!(l3.resolve_prelude(&mut owners).is_empty());
        // Intra-list takeover: A read, then B written -> activation in the list.
        let mut l4 = ListAliasTracker::<u64>::new(true);
        assert!(!l4.record_touch(10, &10, &a, SRV));
        assert!(l4.record_touch(20, &20, &b, RTV));
        assert!(!l4.record_touch(20, &20, &b, RTV), "a second write of B is no activation");
        assert!(l4.resolve_prelude(&mut owners).is_empty());
        // A written again after B took page 6: prelude activation.
        let mut l5 = ListAliasTracker::<u64>::new(true);
        assert!(!l5.record_touch(10, &10, &a, RTV));
        assert_eq!(l5.resolve_prelude(&mut owners), vec![10]);
    }

    #[test]
    fn tile_ownership_finds_two_live_textures_on_one_tile() {
        let mut owners = OwnerTable::default();
        let a = AliasFootprint::new(9, &[0, 1, 2, 3]);
        let b = AliasFootprint::new(9, &[3, 4]);
        let c = AliasFootprint::new(9, &[8]);
        let mut l1 = ListAliasTracker::<u64>::new(true);
        l1.record_touch(1, &1, &a, RTV);
        l1.resolve_prelude(&mut owners);
        let mut l2 = ListAliasTracker::<u64>::new(true);
        l2.record_touch(2, &2, &b, RTV);
        // In the list: A's page 3 written by B since.
        assert_eq!(l2.written_by_other(1, &a), Some(2));
        assert_eq!(l2.written_by_other(2, &b), None);
        assert_eq!(l2.written_by_other(3, &c), None);
        l2.resolve_prelude(&mut owners);
        // Across lists: a read of A now finds B's writes on page 3.
        let l3 = ListAliasTracker::<u64>::new(true);
        assert_eq!(l3.local_writer_conflict(1, &a, |p| Some(owners.owner(9, p))), Some(2));
        assert_eq!(l3.local_writer_conflict(2, &b, |p| Some(owners.owner(9, p))), None);
        // A written again in the list: its own writes count before the table's.
        let mut l4 = ListAliasTracker::<u64>::new(true);
        l4.record_touch(1, &1, &a, RTV);
        assert_eq!(l4.local_writer_conflict(1, &a, |p| Some(owners.owner(9, p))), None);
        assert_eq!(l4.local_writer_conflict(2, &b, |p| Some(owners.owner(9, p))), Some(1));
    }

    #[test]
    fn whole_pages_leave_out_pages_shared_with_neighbours() {
        let k = TILE_BYTES as usize;
        // Aligned both ends: all pages.
        assert_eq!(whole_pages(4 * k, 2 * TILE_BYTES, &[7, 8]), Ok(vec![7, 8]));
        // Starts inside a page: the first goes (and the last, shared at the end).
        assert_eq!(whole_pages(4 * k + 4096, 2 * TILE_BYTES, &[7, 8, 9]), Ok(vec![8]));
        // Ends inside a page: the last goes.
        assert_eq!(whole_pages(4 * k, TILE_BYTES + 4096, &[7, 8]), Ok(vec![7]));
        // Inside two pages shared at both ends: refused.
        assert_eq!(whole_pages(4 * k + 4096, TILE_BYTES, &[7, 8]), Err(Refusal::Boundary));
        // A page twice: refused.
        assert_eq!(whole_pages(4 * k, 3 * TILE_BYTES, &[7, 8, 7]), Err(Refusal::RepeatedPage));
    }

    #[test]
    fn coverage_needs_every_tile_once() {
        assert!(covers_exactly(4, &[(0, 2), (2, 2)]));
        assert!(!covers_exactly(4, &[(0, 2)]), "a second plane left unmapped");
        assert!(!covers_exactly(4, &[(0, 3), (2, 2)]), "a tile mapped twice");
        assert!(!covers_exactly(4, &[(3, 2)]), "past the end");
        assert!(covers_exactly(0, &[]));
    }

    #[test]
    fn discard_states_follow_the_flags() {
        assert_eq!(discard_state(0x1 | 0x4), Some(0x4));
        assert_eq!(discard_state(0x2), Some(0x10));
        assert_eq!(discard_state(0x4), Some(0x8));
        assert_eq!(discard_state(0x8), None);
    }

    /// Two reserved textures on the same heap tiles, on the real adapter:
    /// A drawn, then B activated (aliasing barrier and discard, as
    /// `record_activation` records it, from a state the discard does not
    /// take), drawn and read whole; then B mapped elsewhere while the queue
    /// is idle, and both drawn and read: each keeps its own pixels.
    #[test]
    fn activation_and_idle_remap_on_the_adapter() {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
        use windows::core::s;

        let Some((adapter, name, _)) = victory_shader::emit::host::hardware_adapter() else {
            return;
        };
        let mut dev: Option<ID3D12Device> = None;
        // SAFETY: plain hardware device creation.
        if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut dev) }.is_err() {
            return;
        }
        let Some(device) = dev else { return };
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: plain feature query.
        if unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut opts).cast(), std::mem::size_of_val(&opts) as u32)
        }
        .is_err()
            || opts.ResourceHeapTier.0 < D3D12_RESOURCE_HEAP_TIER_2.0
            || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
        {
            return;
        }
        eprintln!("alias activation test on {name}");
        const W: u32 = 256;
        const H: u32 = 256; // 256 KiB of RGBA8: 4 tiles
        const SHADER: &[u8] = br#"
#define RS "RootFlags(0), RootConstants(num32BitConstants=4, b0)"
cbuffer C : register(b0) { float4 colour; };
[RootSignature(RS)]
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
[RootSignature(RS)]
float4 ps() : SV_Target { return colour; }
"#;
        // SAFETY: a self-contained test on its own device: every object is
        // live while the lists that name them run (each run is waited for).
        unsafe {
            let compile = |entry, target| -> ID3DBlob {
                let mut blob = None;
                D3DCompile(SHADER.as_ptr().cast(), SHADER.len(), s!("alias"), None, None, entry, target, 0, 0, &mut blob, None)
                    .expect("compile");
                blob.expect("blob")
            };
            let (vs, ps) = (compile(s!("vs"), s!("vs_5_1")), compile(s!("ps"), s!("ps_5_1")));
            let vs_bytes = std::slice::from_raw_parts(vs.GetBufferPointer().cast::<u8>(), vs.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, vs_bytes).expect("root");
            let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.GetBufferPointer(), BytecodeLength: vs.GetBufferSize() },
                PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.GetBufferPointer(), BytecodeLength: ps.GetBufferSize() },
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            pso_desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            pso_desc.BlendState.RenderTarget[0].RenderTargetWriteMask = 0xf;
            let pso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&pso_desc).expect("pso");

            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .expect("queue");
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
            list.Close().expect("close");
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            let event = CreateEventW(None, false, false, None).expect("event");
            let mut fence_val = 0u64;
            let mut run = |f: &dyn Fn(&ID3D12GraphicsCommandList)| {
                alloc.Reset().expect("alloc reset");
                list.Reset(&alloc, None).expect("list reset");
                f(&list);
                list.Close().expect("list close");
                queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).expect("cast"))]);
                fence_val += 1;
                queue.Signal(&fence, fence_val).expect("signal");
                if fence.GetCompletedValue() < fence_val {
                    fence.SetEventOnCompletion(fence_val, event).expect("event");
                    WaitForSingleObject(event, INFINITE);
                }
            };

            let mut heap: Option<ID3D12Heap> = None;
            device
                .CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: 8 * TILE_BYTES,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        ..Default::default()
                    },
                    &mut heap,
                )
                .expect("heap");
            let heap = heap.expect("heap");
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(W),
                Height: H,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let map = |r: &ID3D12Resource, first_tile: u32| {
                let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
                let region = D3D12_TILE_REGION_SIZE { NumTiles: 4, ..Default::default() };
                let flag = D3D12_TILE_RANGE_FLAG_NONE;
                let count = 4u32;
                queue.UpdateTileMappings(
                    r,
                    1,
                    Some(&raw const coord),
                    Some(&raw const region),
                    &heap,
                    1,
                    Some(&raw const flag),
                    Some(&raw const first_tile),
                    Some(&raw const count),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            };
            let reserved = || -> ID3D12Resource {
                let mut r: Option<ID3D12Resource> = None;
                device
                    .CreateReservedResource(&desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut r)
                    .expect("reserved");
                r.expect("reserved")
            };
            let (a, b) = (reserved(), reserved());
            let mut total = 0u32;
            device.GetResourceTiling(&a, Some(&mut total), None, None, None, 0, std::ptr::null_mut());
            assert_eq!(total, 4, "a 256x256 RGBA8 texture is 4 tiles");
            map(&a, 0);
            map(&b, 0);
            let rtv_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 2,
                    ..Default::default()
                })
                .expect("rtv heap");
            let inc = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
            let rtv_a = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            let rtv_b = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_a.ptr + inc };
            device.CreateRenderTargetView(&a, None, rtv_a);
            device.CreateRenderTargetView(&b, None, rtv_b);
            let mut rb: Option<ID3D12Resource> = None;
            let pitch = W * 4;
            let slot_bytes = u64::from(pitch * H);
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: slot_bytes * 2,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb,
                )
                .expect("readback");
            let rb = rb.expect("readback");
            let draw = |cmd: &ID3D12GraphicsCommandList, rtv: D3D12_CPU_DESCRIPTOR_HANDLE, colour: [f32; 4]| {
                cmd.SetPipelineState(&pso);
                cmd.SetGraphicsRootSignature(&root);
                cmd.SetGraphicsRoot32BitConstants(0, 4, colour.as_ptr().cast(), 0);
                cmd.OMSetRenderTargets(1, Some(&raw const rtv), false, None);
                cmd.RSSetViewports(&[D3D12_VIEWPORT { Width: W as f32, Height: H as f32, MaxDepth: 1.0, ..Default::default() }]);
                cmd.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: W as i32, bottom: H as i32 }]);
                cmd.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                cmd.DrawInstanced(3, 1, 0, 0);
            };
            let trans = |r: &ID3D12Resource, before: u32, after: u32| {
                crate::host::transition(r, D3D12_RESOURCE_STATES(before as i32), D3D12_RESOURCE_STATES(after as i32))
            };
            let copy_out = |cmd: &ID3D12GraphicsCommandList, src: &ID3D12Resource, slot: u64| {
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(rb.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: slot * slot_bytes,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: W,
                                Height: H,
                                Depth: 1,
                                RowPitch: pitch,
                            },
                        },
                    },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(src.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                cmd.CopyTextureRegion(&dst, 0, 0, 0, &src_loc, None);
                let _ = std::mem::ManuallyDrop::into_inner(dst.pResource);
                let _ = std::mem::ManuallyDrop::into_inner(src_loc.pResource);
            };
            let all_pixels = |slot: u64, want: [u8; 4], label: &str| {
                let mut ptr = std::ptr::null_mut();
                rb.Map(0, None, Some(&mut ptr)).expect("map");
                let bytes = std::slice::from_raw_parts(ptr.cast::<u8>().add((slot * slot_bytes) as usize), slot_bytes as usize);
                let bad = |px: &&[u8]| px.iter().zip(want).any(|(g, w)| g.abs_diff(w) > 1);
                let wrong = bytes.chunks_exact(4).filter(bad).count();
                let first = bytes.chunks_exact(4).find(bad).map(<[u8]>::to_vec);
                rb.Unmap(0, None);
                assert_eq!(wrong, 0, "{label}: {wrong} of {} pixels wrong, first {first:?}", W * H);
            };
            const RT: u32 = 0x4;
            const COPY_SRC: u32 = 0x800;
            let rt_flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 as u32;

            // A drawn red and read.
            run(&|cmd| {
                cmd.DiscardResource(&a, None);
                draw(cmd, rtv_a, [1.0, 0.0, 0.0, 1.0]);
                cmd.ResourceBarrier(&[trans(&a, RT, COPY_SRC)]);
                copy_out(cmd, &a, 0);
            });
            all_pixels(0, [255, 0, 0, 255], "A");

            // B activated from COPY_SOURCE (the discard moves it to
            // RENDER_TARGET and back), then drawn green over the whole of
            // it: every pixel green.
            run(&|cmd| {
                cmd.ResourceBarrier(&[trans(&b, RT, COPY_SRC)]);
                record_activation(cmd, &b, rt_flags, COPY_SRC, false);
                cmd.ResourceBarrier(&[trans(&b, COPY_SRC, RT)]);
                draw(cmd, rtv_b, [0.0, 1.0, 0.0, 1.0]);
                cmd.ResourceBarrier(&[trans(&b, RT, COPY_SRC)]);
                copy_out(cmd, &b, 1);
            });
            all_pixels(1, [0, 255, 0, 255], "B after activation");

            // A activated again in the state RENDER_TARGET, drawn blue.
            run(&|cmd| {
                cmd.ResourceBarrier(&[trans(&a, COPY_SRC, RT)]);
                record_activation(cmd, &a, rt_flags, RT, false);
                draw(cmd, rtv_a, [0.0, 0.0, 1.0, 1.0]);
                cmd.ResourceBarrier(&[trans(&a, RT, COPY_SRC)]);
                copy_out(cmd, &a, 0);
            });
            all_pixels(0, [0, 0, 255, 255], "A activated again");

            // Remap B onto tiles 4..8 while the queue is idle (every run is
            // waited for): A and B then live at once.
            map(&b, 4);
            run(&|cmd| {
                record_activation(cmd, &b, rt_flags, COPY_SRC, false);
                record_activation(cmd, &a, rt_flags, COPY_SRC, false);
                cmd.ResourceBarrier(&[trans(&a, COPY_SRC, RT), trans(&b, COPY_SRC, RT)]);
                draw(cmd, rtv_a, [1.0, 1.0, 0.0, 1.0]);
                draw(cmd, rtv_b, [0.0, 1.0, 1.0, 1.0]);
                cmd.ResourceBarrier(&[trans(&a, RT, COPY_SRC), trans(&b, RT, COPY_SRC)]);
                copy_out(cmd, &a, 0);
                copy_out(cmd, &b, 1);
            });
            all_pixels(0, [255, 255, 0, 255], "A beside B after B's remap");
            all_pixels(1, [0, 255, 255, 255], "B on its own tiles after the remap");
            // A written once more: B, now on its own tiles, keeps its pixels.
            run(&|cmd| {
                cmd.ResourceBarrier(&[trans(&a, COPY_SRC, RT)]);
                draw(cmd, rtv_a, [1.0, 0.0, 1.0, 1.0]);
                copy_out(cmd, &b, 1);
            });
            all_pixels(1, [0, 255, 255, 255], "B untouched by A after the remap");
            let _ = CloseHandle(event);
        }
    }
}
