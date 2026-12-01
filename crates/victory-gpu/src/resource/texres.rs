//! `VICTORY_TEX_RESIDENCY=1` (off by default; it needs
//! `VICTORY_SAMPLED_MARKS=1` and does nothing without it): a residency
//! manager for the host copies of title textures. Without it nothing ever
//! leaves the card for room: a texture a slot shaders pick by index still
//! shows stays, used or not (the title's bindless heap points at tens of
//! thousands of textures no shader samples), the card sits at its budget,
//! and new textures are made from their small levels and wait to grow
//! (`VICTORY_SMALL_WHEN_FULL`; 10,000-38,000 of them on an RTX 5070 at
//! Series X, native 1440p).
//!
//! Use. A texture is in use only when a shader sampled it lately through
//! a slot (the marks, `crate::sampled`), a draw's table showed one of its
//! slots lately (the table binds it directly), or a list asked for its host
//! copy lately (`Hosted::used`). A slot that merely points at it does not
//! count. A texture shown by a slot whose use cannot be known (a list's
//! dynamic slot, a sampler heap's, a slot past the marks, or no readback of
//! the marks yet) is never evicted. Its last use is the latest of those.
//!
//! Target. The card's use as the texture queue weighs it
//! (`super::queue_use`: in use less what lies free in texture blocks, plus
//! what is kept for buffer copies and render targets) is kept at or under
//! the budget less `VICTORY_TEX_RESIDENCY_HEADROOM_MB` (700), never above
//! `VICTORY_TEX_RESIDENCY_MAX_MB` (10,000). The texture queue's room line is
//! that target while this is on (`super::room_line`), so the room eviction
//! makes is the room new textures and the small ones growing get whole.
//!
//! Eviction. Over the target, the textures unused longest are evicted
//! whole (not shrunk) until the card is `VICTORY_TEX_RESIDENCY_BAND_MB`
//! (256) under it, at most `VICTORY_TEX_RESIDENCY_STEP_MB` (1,024) a look,
//! the look's work under the table's lock held for a few milliseconds at a
//! time. Only a texture unused for [`Settings::idle_ms`] and
//! [`Settings::idle_frames`] (8 s and 240 frames) is evicted, one back from
//! eviction only after four times that ([`PROTECT`]): hysteresis, so that
//! what the camera turns back to is not evicted again at once. Of those, the
//! least recently used go first, the larger first among equals.
//!
//! An evicted texture keeps a tiny copy: its smallest levels, of
//! `VICTORY_TEX_RESIDENCY_TINY_KB` (16) KiB or less. As `super::grow_small`
//! grows a texture, the other way: its copy is taken out (kept in
//! `super::REPLACED` for the threads about to record its use, then retired
//! behind the running submissions) and its slots are due at the next pass,
//! which makes the tiny copy and uploads it. The slots hold the old copy and
//! go on showing it until that upload has run, so a slot never shows the
//! neutral texture, white, or another texture: the whole copy, then the
//! tiny one of the same texture.
//!
//! Back. The slots of an evicted texture are looked at after every readback
//! of the marks (which come every 4 frames while anything is evicted): one
//! a shader marked or a table showed, or a tiny copy a list asked for, is
//! made whole at once: its slots are due, and every view heap runs a texture
//! pass before its next draw (`HostHeap::hurry_pass`), the tiny copy shown
//! until that upload has run. The frames from the mark to the whole copy are
//! counted (the aim: none).
//!
//! What is never touched: render targets, depth, textures written through
//! unordered access (`super::fills`), textures the host GPU wrote, textures
//! placed where a target is, tiled or aliased copies, a copy a list holds
//! (in flight), and textures made small for want of room (their own path).
//!
//! Every 600 frames a line says how it went.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Condvar, Mutex};

use crate::descriptor::WatchSlot;

use super::{REPLACED, Resource, TARGETS_AT, This, fills, small_base, table_part, textures};

/// A texture back from eviction is evicted again only after this many
/// times the idle time.
const PROTECT: u64 = 4;
/// Textures looked at under one hold of the table's lock.
const PART: usize = 4096;
/// The longest one hold of the table's lock lasts while evicting.
const HOLD_MS: u128 = 4;
/// The least time between two looks for textures to evict.
const LOOK_MS: u64 = 500;
/// Bytes evicted this recently count as on their way off the card.
const PENDING_MS: u64 = 3_000;
/// Frames between two report lines.
const REPORT_FRAMES: u64 = 600;
/// A list asking for a tiny copy this many frames after it was first seen
/// uses it (before, its making and upload may still ask).
const ASKED_AFTER: u64 = 30;
/// The thread looks at least this often.
const TICK_MS: u64 = 100;

const MIB: u64 = 1 << 20;

/// The switches, read once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Settings {
    /// Under the card's budget.
    headroom: u64,
    /// The target never above this.
    most: u64,
    /// Evicting goes on to this far under the target.
    band: u64,
    /// The most bytes evicted at one look.
    step: u64,
    /// Unused this long and this many frames: idle.
    idle_ms: u64,
    idle_frames: u64,
    /// A tiny copy takes at most this many bytes of the console layout.
    tiny: u64,
    /// Host copies smaller than this are not worth evicting.
    least: u64,
}

fn settings() -> &'static Settings {
    static S: std::sync::OnceLock<Settings> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok());
        Settings {
            headroom: num("VICTORY_TEX_RESIDENCY_HEADROOM_MB").unwrap_or(700).clamp(128, 4096) * MIB,
            most: num("VICTORY_TEX_RESIDENCY_MAX_MB").unwrap_or(10_000).clamp(1024, 1 << 20) * MIB,
            band: num("VICTORY_TEX_RESIDENCY_BAND_MB").unwrap_or(256).clamp(32, 2048) * MIB,
            step: num("VICTORY_TEX_RESIDENCY_STEP_MB").unwrap_or(1024).clamp(64, 8192) * MIB,
            idle_ms: num("VICTORY_TEX_RESIDENCY_IDLE_MS").unwrap_or(8_000).clamp(1_000, 600_000),
            idle_frames: num("VICTORY_TEX_RESIDENCY_IDLE_FRAMES").unwrap_or(240).clamp(60, 100_000),
            tiny: num("VICTORY_TEX_RESIDENCY_TINY_KB").unwrap_or(16).clamp(1, 1024) << 10,
            least: num("VICTORY_TEX_RESIDENCY_LEAST_KB").unwrap_or(256).clamp(16, 1 << 20) << 10,
        }
    })
}

/// Whether texture residency is on: `VICTORY_TEX_RESIDENCY=1` with the
/// marks (`VICTORY_SAMPLED_MARKS=1`); without them it says so once and is
/// off, for no texture's use would be known.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if !std::env::var_os("VICTORY_TEX_RESIDENCY").is_some_and(|v| v == "1") {
            return false;
        }
        if !victory_shader::emit::sampled_marks_on() {
            tracing::warn!(
                "texture residency (VICTORY_TEX_RESIDENCY=1) needs VICTORY_SAMPLED_MARKS=1: without the marks no texture's use is known; it is off"
            );
            return false;
        }
        let s = settings();
        tracing::info!(
            "texture residency (VICTORY_TEX_RESIDENCY=1): the card is kept at or under its budget less {} MB (never above {} MB); over it, \
             the textures no shader sampled and no table showed for {} s and {} frames are evicted whole, least recently used first, \
             to {} MB under it, at most {} MB a look; each keeps a tiny copy of {} KiB at most; one read again is made whole at once",
            s.headroom / MIB,
            s.most / MIB,
            s.idle_ms / 1000,
            s.idle_frames,
            s.band / MIB,
            s.step / MIB,
            s.tiny >> 10
        );
        true
    })
}

/// The card's target for a budget of `budget` bytes.
pub(crate) fn target(budget: u64) -> u64 {
    let s = settings();
    target_for(budget, s.headroom, s.most)
}

// --- The policy (pure, for the tests) ---------------------------------------

/// The target: the budget less the headroom, never above `most`.
pub(super) fn target_for(budget: u64, headroom: u64, most: u64) -> u64 {
    budget.saturating_sub(headroom).min(most)
}

/// What a look does with the card's use `weighed` of `target`: whether
/// eviction is on from here (`active`: it was after the last look) and how
/// many bytes to evict now, less `pending` on their way off already, at
/// most `step`. It starts once the card is over the target and goes on to
/// `band` under it: the card does not sit on one line, evicting and growing
/// again every look.
pub(super) fn plan(active: bool, weighed: u64, target: u64, band: u64, pending: u64, step: u64) -> (bool, u64) {
    if !active && weighed <= target {
        return (false, 0);
    }
    match weighed.saturating_sub(target.saturating_sub(band)) {
        0 => (false, 0),
        over => (true, over.saturating_sub(pending).min(step)),
    }
}

/// A texture a look found that may be evicted: its address, its last use
/// (a frame), whether it came back from eviction lately, its copy's bytes
/// and raw pointer, the level its tiny copy begins at, and its slots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Candidate {
    pub(super) at: usize,
    pub(super) last: u64,
    pub(super) back: bool,
    pub(super) bytes: u64,
    pub(super) raw: usize,
    pub(super) base: u32,
    pub(super) watch: Vec<WatchSlot>,
}

/// Whether a texture last used in frame `last` is idle: used in frame
/// `cutoff` or before (`protected`, for one back from eviction lately) or
/// never.
pub(super) fn idle(last: u64, back: bool, cutoff: u64, protected: u64) -> bool {
    last <= if back { protected } else { cutoff }
}

/// Of `found`, the idle ones ([`idle`]), least recently used first and the
/// larger first among equals, until their bytes cover `need`.
pub(super) fn choose(mut found: Vec<Candidate>, cutoff: u64, protected: u64, need: u64) -> Vec<Candidate> {
    if need == 0 {
        return Vec::new();
    }
    found.retain(|c| idle(c.last, c.back, cutoff, protected));
    found.sort_by(|a, b| a.last.cmp(&b.last).then(b.bytes.cmp(&a.bytes)).then(a.at.cmp(&b.at)));
    let mut sum = 0u64;
    found
        .into_iter()
        .take_while(|c| {
            let more = sum < need;
            sum += c.bytes;
            more
        })
        .collect()
}

/// The frames a texture last used in `ms`-old moments must be idle for:
/// the cutoff frame, both `frames` back and as many as `ms` take (by the
/// ring of (frame, ms) points); `None` while the ring cannot say.
fn cutoff_frame(ring: &VecDeque<(u64, u64)>, frame: u64, now_ms: u64, ms: u64, frames: u64) -> Option<u64> {
    let by_time = super::frame_at(ring, now_ms.checked_sub(ms)?)?;
    Some(by_time.min(frame.saturating_sub(frames)))
}

// --- The state ---------------------------------------------------------------

/// An evicted texture.
struct Evicted {
    /// The level its tiny copy begins at.
    base: u32,
    /// The copy it had (its slots show it until the tiny one is shown).
    old: usize,
    /// The tiny copy once made (0: not yet), and the frame it was seen.
    tiny: usize,
    tiny_frame: u64,
    /// When it was evicted (a frame).
    frame: u64,
    /// Its title slots.
    watch: Vec<WatchSlot>,
}

/// A texture made whole again on use, until its whole copy is shown.
struct Coming {
    /// The level the tiny copy began at.
    base: u32,
    /// The frame a slot showing its tiny copy was used (0: it came back
    /// before its tiny copy was shown).
    sampled: u64,
}

#[derive(Default)]
struct State {
    evicted: HashMap<usize, Evicted>,
    coming: HashMap<usize, Coming>,
    /// Textures back from eviction, and the frame they came back.
    back: HashMap<usize, u64>,
    /// (frame, ms) a point every quarter second, two minutes of them.
    ring: VecDeque<(u64, u64)>,
    active: bool,
    next_look_ms: u64,
    /// (ms, bytes) of the last looks' evictions.
    pending: VecDeque<(u64, u64)>,
    /// The last look's counts: title textures with a host copy, of them
    /// whole and small (made small for want of room, or evicted).
    hosted: [u64; 3],
    last_report: u64,
}

static STATE: std::sync::LazyLock<Mutex<State>> = std::sync::LazyLock::new(Default::default);

/// The addresses of evicted textures, for the texture pass and the marks
/// ([`evicted_tiny`], [`watching`]); not under [`STATE`]'s lock.
static EVICTED_AT: std::sync::LazyLock<Mutex<HashSet<usize>>> = std::sync::LazyLock::new(Default::default);
static EVICTED_N: AtomicUsize = AtomicUsize::new(0);

/// Wakes the thread ([`poke`]).
static WAKE: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());

/// For the report, since the start: textures evicted, their bytes, back
/// before their tiny copy was shown, tiny copies used (and made whole),
/// tiny copies shown whole again and the frames that took (sum, most),
/// looks, candidates found idle, those whose use is not known, those used
/// lately, bytes grown from small since residency started.
static COUNTS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
const N_EVICTED: usize = 0;
const N_BYTES: usize = 1;
const N_BACK_EARLY: usize = 2;
const N_TINY_USED: usize = 3;
const N_TINY_DONE: usize = 4;
const N_TINY_FRAMES: usize = 5;
const N_TINY_MOST: usize = 6;
const N_LOOKS: usize = 7;
const N_IDLE: usize = 8;
const N_UNKNOWN: usize = 9;
const N_USED: usize = 10;

/// Whether texture `this` is evicted to its tiny copy: the texture pass
/// makes that copy whatever the room (it is tiny), so that its slots let
/// the whole one go.
pub(crate) fn evicted_tiny(this: This) -> bool {
    !this.is_null()
        && EVICTED_N.load(Relaxed) > 0
        && EVICTED_AT.lock().unwrap_or_else(|e| e.into_inner()).contains(&(this as usize))
}

/// Whether textures are evicted (the marks then come every few frames).
pub(crate) fn watching() -> bool {
    EVICTED_N.load(Relaxed) > 0
}

/// A readback of the marks completed: the thread looks at the slots of the
/// evicted textures now.
pub(crate) fn poke() {
    if EVICTED_N.load(Relaxed) == 0 {
        return;
    }
    let (lock, cv) = &WAKE;
    *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
    cv.notify_one();
}

fn set_evicted(at: usize, evicted: bool) {
    let mut set = EVICTED_AT.lock().unwrap_or_else(|e| e.into_inner());
    if evicted {
        set.insert(at);
    } else {
        set.remove(&at);
    }
    EVICTED_N.store(set.len(), Relaxed);
}

/// Starts the thread, once, when on. Cheap otherwise.
pub(crate) fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    if !on() {
        return;
    }
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("victory-texres".into()).spawn(|| {
            loop {
                {
                    let (lock, cv) = &WAKE;
                    let mut woken = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if !*woken {
                        woken = cv
                            .wait_timeout(woken, std::time::Duration::from_millis(TICK_MS))
                            .map_or_else(|e| e.into_inner().0, |(g, _)| g);
                    }
                    *woken = false;
                }
                tick();
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "texture residency: no thread, nothing is evicted");
        }
    });
}

fn tick() {
    let Some(host) = crate::host::host() else { return };
    let frame = crate::frame::current();
    let now_ms = crate::host::now_ms();
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if st.ring.back().is_none_or(|&(_, ms)| now_ms >= ms + 250) {
        st.ring.push_back((frame, now_ms));
    }
    while st.ring.len() > 480 {
        st.ring.pop_front();
    }
    regrow(&mut st, frame);
    shown_whole(&mut st, frame);
    let s = *settings();
    let cutoff = cutoff_frame(&st.ring, frame, now_ms, s.idle_ms, s.idle_frames);
    let protected = cutoff_frame(&st.ring, frame, now_ms, s.idle_ms * PROTECT, s.idle_frames * PROTECT);
    // Back from eviction before the protected cutoff: no longer protected.
    if let Some(protected) = protected {
        st.back.retain(|_, &mut at| at > protected);
    }
    st.pending.retain(|&(ms, _)| now_ms < ms + PENDING_MS);
    let memory = host.video_memory();
    let weighed = memory.map(|m| super::queue_use(Some(m), m[1]));
    if frame >= st.last_report + REPORT_FRAMES {
        let first = st.last_report == 0;
        st.last_report = frame;
        if !first {
            drop(st);
            let hosted = count_hosted();
            st = STATE.lock().unwrap_or_else(|e| e.into_inner());
            st.hosted = hosted;
            report(&st, memory, weighed, frame);
        }
    }
    if now_ms < st.next_look_ms {
        return;
    }
    let (Some([budget, ..]), Some(weighed)) = (memory, weighed) else { return };
    let pending = st.pending.iter().map(|&(_, b)| b).sum();
    let (active, need) = plan(st.active, weighed, target(budget), s.band, pending, s.step);
    st.active = active;
    if need == 0 {
        return;
    }
    st.next_look_ms = now_ms + LOOK_MS;
    let (Some(cutoff), Some(protected)) = (cutoff, protected) else { return };
    COUNTS[N_LOOKS].fetch_add(1, Relaxed);
    let skip: HashSet<usize> = st.evicted.keys().chain(st.coming.keys()).copied().collect();
    let back: HashMap<usize, u64> = st.back.clone();
    drop(st);
    let found = look(&skip, &s);
    let raws: HashSet<usize> = found.iter().map(|c| c.2).collect();
    // The marks speak for a slot only with a readback after the cutoff.
    let uses = crate::descriptor::last_use(&raws, frame, cutoff + 1);
    let mut candidates = Vec::new();
    for (at, used, raw, bytes, base) in found {
        let Some(u) = uses.get(&raw) else {
            // No slot shows it: the idle sweep's, not ours.
            continue;
        };
        if u.unknown {
            COUNTS[N_UNKNOWN].fetch_add(1, Relaxed);
            continue;
        }
        let back_at = back.get(&at).copied();
        let last = u.last.max(used).max(back_at.unwrap_or(0));
        if idle(last, back_at.is_some(), cutoff, protected) {
            COUNTS[N_IDLE].fetch_add(1, Relaxed);
        } else {
            COUNTS[N_USED].fetch_add(1, Relaxed);
        }
        candidates.push(Candidate { at, last, back: back_at.is_some(), bytes, raw, base, watch: u.watch.clone() });
    }
    let chosen = choose(candidates, cutoff, protected, need);
    let evicted = evict(chosen, frame, &s);
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let mut bytes = 0;
    for (at, e, b) in evicted {
        bytes += b;
        st.back.remove(&at);
        st.evicted.insert(at, e);
    }
    if bytes > 0 {
        st.pending.push_back((now_ms, bytes));
    }
}

/// The title addresses of render targets and other textures the host
/// writes, copied so that their lock is never taken under the table's.
fn targets() -> HashSet<u64> {
    TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner()).keys().copied().collect()
}

/// Whether title texture `r` (at `at`) and its copy may be evicted, but
/// for its slots: the copy's bytes, raw pointer, and the level its tiny copy
/// begins at.
fn may_evict(at: usize, r: &Resource, targets: &HashSet<u64>, s: &Settings) -> Option<(u64, usize, u32)> {
    if !fills(&r.desc)
        || !r.host.placed.load(Relaxed)
        || r.host.small.load(Relaxed) != 0
        || crate::texture::host_wrote(at)
        || targets.contains(&(r.data() as u64))
    {
        return None;
    }
    let made = r.host.made.try_lock().ok()?;
    let (host, _) = made.as_ref()?;
    // (One a list holds is in flight: not ours.)
    if std::sync::Arc::strong_count(host) != 1 || host.tiled.is_some() || host.aliased_rt.is_some() || host.bytes < s.least {
        return None;
    }
    let base = small_base(&r.desc, s.tiny);
    if base <= host.base {
        return None;
    }
    Some((host.bytes, windows::core::Interface::as_raw(&host.texture) as usize, base))
}

/// The textures that may be evicted but for their slots, a part of the
/// table at a time, those of `skip` left out, as (address, last use of its
/// copy by a list as a frame, raw pointer, bytes, tiny base).
fn look(skip: &HashSet<usize>, s: &Settings) -> Vec<(usize, u64, usize, u64, u32)> {
    let targets = targets();
    let mut out = Vec::new();
    let mut from = 0usize;
    loop {
        let all = textures();
        let (part, next) = table_part(&all, from, PART);
        for at in part {
            if skip.contains(&at) {
                continue;
            }
            // SAFETY: in the table, under its lock: a texture leaves it
            // before it is freed.
            let r = unsafe { &*(at as *const Resource) };
            if let Some((bytes, raw, base)) = may_evict(at, r, &targets, s) {
                out.push((at, r.host.used.load(Relaxed) >> 32, raw, bytes, base));
            }
        }
        drop(all);
        match next {
            Some(next) => from = next,
            None => break,
        }
    }
    out
}

/// Title textures the title fills with a host copy, of them whole and
/// small (made small for want of room, or evicted to their tiny copy).
fn count_hosted() -> [u64; 3] {
    let mut hosted = [0u64; 3];
    let mut from = 0usize;
    loop {
        let all = textures();
        let (part, next) = table_part(&all, from, PART);
        for at in part {
            // SAFETY: in the table, under its lock.
            let r = unsafe { &*(at as *const Resource) };
            if fills(&r.desc) && r.host.made.try_lock().is_ok_and(|m| m.is_some()) {
                hosted[0] += 1;
                hosted[if r.host.small.load(Relaxed) == 0 { 1 } else { 2 }] += 1;
            }
        }
        drop(all);
        match next {
            Some(next) => from = next,
            None => break,
        }
    }
    hosted
}

/// Evicts `chosen`, each looked at again under the table's lock and its
/// own; the table's lock held [`HOLD_MS`] at most at a time. What was
/// evicted, and its bytes.
fn evict(chosen: Vec<Candidate>, frame: u64, s: &Settings) -> Vec<(usize, Evicted, u64)> {
    let mut out = Vec::new();
    if chosen.is_empty() {
        return out;
    }
    let targets = targets();
    let mut rest = chosen.into_iter().peekable();
    while rest.peek().is_some() {
        let all = textures();
        let began = std::time::Instant::now();
        for c in rest.by_ref() {
            if all.contains(&c.at) {
                // SAFETY: in the table, under its lock.
                let r = unsafe { &*(c.at as *const Resource) };
                if let Some(e) = evict_one(&c, r, &targets, frame, s) {
                    out.push((c.at, e, c.bytes));
                }
            }
            if began.elapsed().as_millis() >= HOLD_MS {
                break;
            }
        }
        drop(all);
        std::thread::yield_now();
    }
    let bytes: u64 = out.iter().map(|(.., b)| b).sum();
    COUNTS[N_EVICTED].fetch_add(out.len() as u64, Relaxed);
    COUNTS[N_BYTES].fetch_add(bytes, Relaxed);
    out
}

fn evict_one(c: &Candidate, r: &Resource, targets: &HashSet<u64>, frame: u64, s: &Settings) -> Option<Evicted> {
    if may_evict(c.at, r, targets, s) != Some((c.bytes, c.raw, c.base)) {
        return None;
    }
    // (Used by a list since the look: kept.)
    if r.host.used.load(Relaxed) >> 32 > c.last {
        return None;
    }
    let mut made = r.host.made.try_lock().ok()?;
    let same = made.as_ref().is_some_and(|(host, _)| {
        std::sync::Arc::strong_count(host) == 1 && windows::core::Interface::as_raw(&host.texture) as usize == c.raw
    });
    if !same {
        return None;
    }
    // As `grow_small`, the other way: under the lock the next use must not
    // find the old staging state; the new copy begins at `base`.
    r.host.small.store(c.base, Relaxed);
    set_evicted(c.at, true);
    crate::texture::unstage(c.at as This);
    r.host.grown.store(true, Relaxed);
    let old = made.take();
    drop(made);
    if let Some(old) = old {
        if crate::pagemap::on() {
            super::pagemap_host(r, false);
        }
        REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
    }
    // Its slots are due at the next pass: they show the old copy until the
    // tiny one is uploaded.
    super::remade_due(r);
    Some(Evicted { base: c.base, old: c.raw, tiny: 0, tiny_frame: 0, frame, watch: c.watch.clone() })
}

/// Evicted textures used again get their levels back at once: made whole at
/// the next pass (hurried), their slots showing the tiny copy until then.
fn regrow(st: &mut State, frame: u64) {
    if st.evicted.is_empty() {
        return;
    }
    // The tiny copies made since, and the ones a list asked for.
    let mut asked: Vec<(usize, u64)> = Vec::new();
    {
        let Ok(all) = super::TEXTURES.try_lock() else { return };
        let mut gone = Vec::new();
        for (&at, e) in st.evicted.iter_mut() {
            if !all.contains(&at) {
                gone.push(at);
                continue;
            }
            // SAFETY: in the table, under its lock.
            let r = unsafe { &*(at as *const Resource) };
            // Grown by another way, or taken out: no longer ours.
            if r.host.small.load(Relaxed) != e.base {
                gone.push(at);
                continue;
            }
            if let Ok(made) = r.host.made.try_lock()
                && let Some((host, _)) = made.as_ref()
            {
                let raw = windows::core::Interface::as_raw(&host.texture) as usize;
                if e.tiny != raw {
                    e.tiny = raw;
                    e.tiny_frame = frame;
                }
                // A list asked for the tiny copy well after it was made (its
                // making and upload ask too): in use.
                let used = r.host.used.load(Relaxed) >> 32;
                if used > e.tiny_frame + ASKED_AFTER {
                    asked.push((at, used));
                }
            }
        }
        for at in gone {
            st.evicted.remove(&at);
            set_evicted(at, false);
        }
    }
    // The slots: one a shader marked or a table showed since the eviction.
    for (&at, e) in st.evicted.iter() {
        let raws = [e.old, e.tiny];
        if let Some((used, raw)) = crate::descriptor::watched_use(&e.watch, &raws[..1 + usize::from(e.tiny != 0)], e.frame, frame)
        {
            // Used through a slot that showed the tiny copy: a tiny one seen.
            asked.push((at, if e.tiny != 0 && raw == e.tiny { used.max(1) } else { 0 }));
        }
    }
    if asked.is_empty() {
        return;
    }
    let mut grew = 0u64;
    {
        let Ok(all) = super::TEXTURES.try_lock() else { return };
        for (at, sampled) in asked {
            let Some(e) = st.evicted.get(&at) else { continue };
            if !all.contains(&at) {
                continue;
            }
            // SAFETY: in the table, under its lock.
            let r = unsafe { &*(at as *const Resource) };
            let Ok(mut made) = r.host.made.try_lock() else { continue };
            let base = e.base;
            if r.host.small.load(Relaxed) != base {
                st.evicted.remove(&at);
                set_evicted(at, false);
                continue;
            }
            r.host.small.store(0, Relaxed);
            if made.as_ref().is_some_and(|(host, _)| host.base > 0) {
                crate::texture::unstage(at as This);
                r.host.grown.store(true, Relaxed);
                if let Some(old) = made.take() {
                    if crate::pagemap::on() {
                        super::pagemap_host(r, false);
                    }
                    REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
                }
                drop(made);
                super::remade_due(r);
            }
            let tiny_shown = st.evicted.get(&at).is_some_and(|e| e.tiny != 0);
            st.evicted.remove(&at);
            set_evicted(at, false);
            st.back.insert(at, frame.max(1));
            if sampled > 0 && tiny_shown {
                COUNTS[N_TINY_USED].fetch_add(1, Relaxed);
                st.coming.insert(at, Coming { base, sampled });
            } else {
                COUNTS[N_BACK_EARLY].fetch_add(1, Relaxed);
            }
            grew += 1;
        }
    }
    if grew > 0 {
        crate::descriptor::hurry_residency();
    }
}

/// Textures made whole on use whose whole copy is shown now: the frames
/// their tiny copy was shown while used.
fn shown_whole(st: &mut State, frame: u64) {
    if st.coming.is_empty() {
        return;
    }
    let Ok(all) = super::TEXTURES.try_lock() else { return };
    st.coming.retain(|&at, c| {
        if !all.contains(&at) {
            return false;
        }
        // SAFETY: in the table, under its lock.
        let r = unsafe { &*(at as *const Resource) };
        let Ok(made) = r.host.made.try_lock() else { return true };
        // Made with more levels than the tiny copy, and its upload run
        // (`grown` cleared: the slots are made from it at the next pass).
        let whole = made
            .as_ref()
            .is_some_and(|(host, _)| host.base < c.base && !host.grown.load(Relaxed));
        if whole {
            let frames = frame.saturating_sub(c.sampled);
            COUNTS[N_TINY_DONE].fetch_add(1, Relaxed);
            COUNTS[N_TINY_FRAMES].fetch_add(frames, Relaxed);
            COUNTS[N_TINY_MOST].fetch_max(frames, Relaxed);
        }
        !whole
    });
}

/// Every [`REPORT_FRAMES`] frames: how it went.
fn report(st: &State, memory: Option<[u64; 4]>, weighed: Option<u64>, frame: u64) {
    static LAST: Mutex<[u64; 11]> = Mutex::new([0; 11]);
    let totals = COUNTS.each_ref().map(|c| c.load(Relaxed));
    // (The most is a maximum, not a sum: reset for the period.)
    COUNTS[N_TINY_MOST].store(0, Relaxed);
    let before = std::mem::replace(&mut *LAST.lock().unwrap_or_else(|e| e.into_inner()), totals);
    let d: [u64; 11] = std::array::from_fn(|i| if i == N_TINY_MOST { totals[i] } else { totals[i].wrapping_sub(before[i]) });
    let [budget, used, ..] = memory.unwrap_or_default();
    let target = target(budget);
    let free = crate::pool::texture_room();
    let waiting_tiny = st.coming.values().filter(|c| c.sampled > 0).count();
    let [hosted, whole, small] = st.hosted;
    tracing::info!(
        "texture residency (VICTORY_TEX_RESIDENCY=1), last {REPORT_FRAMES} frames to frame {frame}: card {} MB in use, weighed {} MB \
         ({} MB free in texture blocks) against a target of {} MB (budget {} MB){}; textures with a host copy {hosted}: whole {whole}, \
         small {small}, evicted to tiny now {}; evicted this period {} ({} MB freed), back before their tiny copy was shown {}; \
         tiny copies sampled {} (shown whole since {} after {:.1} frames on average, {} at most; {waiting_tiny} still tiny); \
         looks {}: idle {} , used lately {}, use not known {}; waiting to grow (VICTORY_SMALL_WHEN_FULL) {}",
        used / MIB,
        weighed.unwrap_or(0) / MIB,
        free / MIB,
        target / MIB,
        budget / MIB,
        if weighed.is_some_and(|w| w > target) { ", over it" } else { "" },
        st.evicted.len(),
        d[N_EVICTED],
        d[N_BYTES] / MIB,
        d[N_BACK_EARLY],
        d[N_TINY_USED],
        d[N_TINY_DONE],
        d[N_TINY_FRAMES] as f64 / d[N_TINY_DONE].max(1) as f64,
        d[N_TINY_MOST],
        d[N_LOOKS],
        d[N_IDLE],
        d[N_USED],
        d[N_UNKNOWN],
        super::small_waiting(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_target_is_the_budget_less_the_headroom_and_never_above_the_most() {
        // RTX 5070: a budget of 10,723 MB: 10,023 less, capped at 10,000.
        assert_eq!(target_for(10_723 * MIB, 700 * MIB, 10_000 * MIB), 10_000 * MIB);
        // A smaller card: the headroom rules.
        assert_eq!(target_for(7_400 * MIB, 700 * MIB, 10_000 * MIB), 6_700 * MIB);
        // No budget: nothing.
        assert_eq!(target_for(500 * MIB, 700 * MIB, 10_000 * MIB), 0);
    }

    #[test]
    fn eviction_starts_over_the_target_and_goes_down_to_the_band() {
        let (target, band, step) = (10_000 * MIB, 256 * MIB, 1024 * MIB);
        // Under the target, not evicting: nothing.
        assert_eq!(plan(false, 9_990 * MIB, target, band, 0, step), (false, 0));
        assert_eq!(plan(false, 10_000 * MIB, target, band, 0, step), (false, 0));
        // Over it: down to the band under it.
        assert_eq!(plan(false, 10_100 * MIB, target, band, 0, step), (true, 356 * MIB));
        // At most a step a look.
        assert_eq!(plan(false, 12_000 * MIB, target, band, 0, step), (true, step));
        // Under the target but still evicting: on to the band (hysteresis).
        assert_eq!(plan(true, 9_900 * MIB, target, band, 0, step), (true, 156 * MIB));
        // What is on its way off counts.
        assert_eq!(plan(true, 9_900 * MIB, target, band, 100 * MIB, step), (true, 56 * MIB));
        assert_eq!(plan(true, 9_900 * MIB, target, band, 500 * MIB, step), (true, 0));
        // Down to the band: stops, and does not start again until over the target.
        assert_eq!(plan(true, 9_744 * MIB, target, band, 0, step), (false, 0));
        assert_eq!(plan(false, 9_900 * MIB, target, band, 0, step), (false, 0));
    }

    fn c(at: usize, last: u64, bytes: u64, back: bool) -> Candidate {
        Candidate { at, last, back, bytes, raw: at + 1, base: 5, watch: Vec::new() }
    }

    #[test]
    fn least_recently_sampled_go_first_until_the_need_is_covered() {
        let found = vec![c(10, 500, 4 * MIB, false), c(20, 100, 4 * MIB, false), c(30, 300, 4 * MIB, false), c(40, 0, 4 * MIB, false)];
        let chosen: Vec<usize> = choose(found.clone(), 1_000, 1_000, 6 * MIB).iter().map(|c| c.at).collect();
        // Never sampled first, then the oldest sample.
        assert_eq!(chosen, [40, 20]);
        assert!(choose(found.clone(), 1_000, 1_000, 0).is_empty());
        let all: Vec<usize> = choose(found, 1_000, 1_000, u64::MAX).iter().map(|c| c.at).collect();
        assert_eq!(all, [40, 20, 30, 10]);
    }

    #[test]
    fn among_equally_old_the_larger_go_first() {
        let found = vec![c(10, 100, 1 * MIB, false), c(20, 100, 16 * MIB, false), c(30, 100, 4 * MIB, false)];
        let chosen: Vec<usize> = choose(found, 1_000, 1_000, 10 * MIB).iter().map(|c| c.at).collect();
        assert_eq!(chosen, [20]);
    }

    #[test]
    fn a_recently_sampled_texture_is_never_evicted() {
        // Sampled after the cutoff: kept whatever the need.
        let found = vec![c(10, 1_001, 64 * MIB, false), c(20, 5_000, 64 * MIB, false), c(30, 900, 1 * MIB, false)];
        let chosen: Vec<usize> = choose(found, 1_000, 400, u64::MAX).iter().map(|c| c.at).collect();
        assert_eq!(chosen, [30]);
        assert!(idle(1_000, false, 1_000, 400));
        assert!(!idle(1_001, false, 1_000, 400));
    }

    #[test]
    fn one_back_from_eviction_waits_longer_hysteresis() {
        // Both last used in frame 500; the cutoff is 1,000, the protected
        // cutoff (four times as far back) 200: only the one never evicted goes.
        let found = vec![c(10, 500, 8 * MIB, true), c(20, 500, 8 * MIB, false)];
        let chosen: Vec<usize> = choose(found.clone(), 1_000, 200, u64::MAX).iter().map(|c| c.at).collect();
        assert_eq!(chosen, [20]);
        // Long unused, it may go again.
        let found = vec![c(10, 150, 8 * MIB, true)];
        assert_eq!(choose(found, 1_000, 200, u64::MAX).len(), 1);
    }

    #[test]
    fn the_cutoff_is_both_frames_and_time_back() {
        let ring: VecDeque<(u64, u64)> = (0..100).map(|i| (i * 10, i * 1_000)).collect();
        // 8 s back from 99,000 ms is frame 910; 240 frames back from 990 is 750.
        assert_eq!(cutoff_frame(&ring, 990, 99_000, 8_000, 240), Some(750));
        // At many frames a second the time rules.
        assert_eq!(cutoff_frame(&ring, 990, 99_000, 50_000, 10), Some(490));
        // Too early for the time: none, nothing is idle yet.
        assert_eq!(cutoff_frame(&ring, 990, 5_000, 8_000, 240), None);
    }

    #[test]
    fn slots_count_only_when_sampled_or_tabled_and_unknown_blocks() {
        use crate::descriptor::LastUse;
        let mut u = LastUse::default();
        // A slot picked by index that no shader marked: no use.
        u.add(true, None, Some(None));
        assert_eq!((u.last, u.unknown), (0, false));
        // One a shader marked in frame 300, one a table showed in 200.
        u.add(true, None, Some(Some(300)));
        u.add(true, Some(200), Some(None));
        assert_eq!((u.slots, u.last, u.unknown), (3, 300, false));
        // A dynamic slot, or one the marks cannot speak for: not known.
        let mut d = LastUse::default();
        d.add(false, None, Some(None));
        assert!(d.unknown);
        let mut m = LastUse::default();
        m.add(true, Some(100), None);
        assert!(m.unknown);
    }

    #[test]
    fn table_stamps_are_read_back_as_frames() {
        use crate::descriptor::tabled_frame;
        assert_eq!(tabled_frame(0, 100), None);
        // Stamped in frame 90 (90 + 1), seen from 100.
        assert_eq!(tabled_frame(91, 100), Some(90));
        assert_eq!(tabled_frame(101, 100), Some(100));
        // Across the wrap of the 31 bits.
        let frame = (1u64 << 31) + 5;
        let stamp = ((frame - 10) as u32).wrapping_add(1) & 0x7fff_ffff;
        assert_eq!(tabled_frame(stamp, frame), Some(frame - 10));
    }
}
