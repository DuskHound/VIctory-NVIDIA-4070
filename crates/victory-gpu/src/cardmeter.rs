//! What the card's time goes to, by kind of list, in every run.
//!
//! The card's clock (`crate::host`) says how long the card had work of
//! ours, not which work. The timing run (`VICTORY_GPU_TIMING`) names every
//! title command but sends each list on its own, which changes the frame,
//! and it never timed the lists the layer adds for itself: the one that
//! brings copies in the card's memory up to date and hashes their pieces
//! again, and the one that compares pieces after a submission's lists.
//! Run 187's table left 64 ms a frame of card time unexplained beside
//! them (40 ms by the count outside timing runs); with draw windows off
//! the card is the frame's limit (run 225: 85 to 98 % busy), so that sum
//! decides what is worth changing.
//!
//! Here a list gets one timestamp where it begins and one where it ends,
//! both resolved into one read-back buffer by the list itself. The card
//! writes them when it gets there; a pair is read a second and a half
//! after it was recorded, when every flight of that time has long landed,
//! and its length goes to the totals by kind. So the frame-rate
//! line's card figures are of the frames of a moment ago: right for the
//! usual frame, not for placing one long frame.
//!
//! On by default in every build, diagnostics or not (it is the card's time by kind of list that
//! `VICTORY_GPU_TIMING` cannot give without changing the frame); `VICTORY_CARD_METER=0` turns it off. Two
//! queries and a resolve a list. The frame-rate line is followed by the
//! per-kind totals ([`line`]).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

/// What a timed list is.
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// Ours: changed bytes go up to copies in the card's memory and their
    /// pieces are hashed again (`Host::card_before`).
    Sync,
    /// Ours: the compare of the pieces a submission's shaders may have
    /// written, and the fetch of the flagged ones inside the flight.
    Check,
    /// Every other host list: the title's own, our present copies.
    Lists,
    /// Inside one of those: from where a pipeline is bound to where the
    /// next one is, or the list ends ([`begin_named`]).
    Pipeline,
    /// With [`times`] only: a list of ours, or a stretch of ours inside a
    /// title's list, the totals above do not name ([`Own`]).
    Own(Own),
}

/// What the layer's own lists and stretches timed with [`times`] are.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Own {
    /// The prelude ahead of a title's list (`Host::record_prelude`): depth
    /// twins, texture uploads and detiles with `VICTORY_PRELUDE_UPLOADS`,
    /// aliasing, the table copies. A list of its own on the drawing queue.
    Prelude = 0,
    /// DLSS's evaluation, inside the title's list that asks for it
    /// (`crate::streamline`): counted in the title's lists too.
    Dlss = 1,
}

const OWNS: usize = 2;
const OWN_NAMES: [&str; OWNS] = [
    "preludes ahead of the title's lists (lists of their own)",
    "DLSS evaluation (inside the title's lists)",
];

/// The title's lists by what they bind, for [`times`]: a class each.
const PASS_NAMES: [&str; 5] = [
    "compute only",
    "draws (vertex/pixel), no compute",
    "mesh draws, no compute",
    "compute and draws mixed",
    "no pipeline (copies, clears, barriers)",
];

/// A title list's class in [`PASS_NAMES`] by the pipelines it binds.
fn pass_class<'a>(names: impl IntoIterator<Item = &'a String>) -> usize {
    let (mut compute, mut mesh, mut draw) = (false, false, false);
    for n in names {
        if n.contains("compute") {
            compute = true;
        }
        if n.contains("mesh") || n.contains("amplification") {
            mesh = true;
        } else if n.contains("vertex") || n.contains("pixel") {
            draw = true;
        }
    }
    match (compute, mesh, draw) {
        (false, false, false) => 4,
        (true, false, false) => 0,
        (false, false, true) => 1,
        (false, true, _) => 2,
        (true, _, _) => 3,
    }
}

/// Whether the card's time is also kept by class of list for a report every
/// 600 frames (`VICTORY_CARD_TIMES=1`; off by default): the layer's preludes
/// and DLSS's evaluation timed too (two more queries and a resolve each), the
/// title's lists by what they bind, and how much of the frame the card was
/// busy at all (the union of every timed list on its clock); with it the
/// windows of title memory asked for most and read over the bus
/// (`crate::shadow::hot_windows_report`). The tool for the next run.
pub(crate) fn times() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on() && std::env::var_os("VICTORY_CARD_TIMES").is_some_and(|v| v == "1"))
}

/// The ticks the card was busy on intervals of its clock, counted once where
/// they overlap, and the ticks from the first beginning to the last end.
/// Sorts `spans`; an interval that does not end after it begins is left out.
fn union_ticks(spans: &mut [(u64, u64)]) -> (u64, u64) {
    spans.sort_unstable();
    let (mut busy, mut open): (u64, Option<(u64, u64)>) = (0, None);
    let mut range = (u64::MAX, 0);
    for &(b, e) in spans.iter() {
        if e <= b {
            continue;
        }
        range = (range.0.min(b), range.1.max(e));
        open = match open {
            Some((ob, oe)) if b <= oe => Some((ob, oe.max(e))),
            Some((ob, oe)) => {
                busy += oe - ob;
                Some((b, e))
            }
            None => Some((b, e)),
        };
    }
    if let Some((ob, oe)) = open {
        busy += oe - ob;
    }
    (busy, range.1.saturating_sub(range.0))
}

/// What [`times`] keeps between its reports.
#[derive(Default)]
struct Times {
    /// By [`Own`]: microseconds and lists.
    own: [(u64, u64); OWNS],
    /// The title's lists by [`PASS_NAMES`]: microseconds and lists.
    pass: [(u64, u64); 5],
    /// The card's busy microseconds (the union), and the microseconds from
    /// the first timed list to the last, of each read.
    busy: u64,
    spanned: u64,
    frames: u64,
}

/// Since the last frame-rate line: microseconds and lists of ours that bring
/// the card's copies up to date (sync), of ours that compare (check), and of
/// every other host list.
static TOTALS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// What [`line`] took from [`TOTALS`] (`crate::host::take`): with it, run
/// totals for the benchmark record ([`totals`]).
static TAKEN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Every pair recorded while the title's Present count (`queue::presented`)
/// was below this has been read into [`TOTALS`]: what the benchmark record's
/// card columns of a row are of. Set by [`collect`].
static READ_UPTO: AtomicU64 = AtomicU64::new(0);

/// For the benchmark record: [`TOTALS`] as run totals, and [`READ_UPTO`].
pub(crate) fn totals() -> ([u64; 6], u64) {
    (
        std::array::from_fn(|i| crate::host::total(&TOTALS[i], &TAKEN[i])),
        READ_UPTO.load(Relaxed),
    )
}

/// Pairs of timestamps in the ring.
const PAIRS: u32 = 32768;
/// A pair is read this long after it was recorded.
const AFTER: std::time::Duration = std::time::Duration::from_millis(1000);

/// A pair being recorded: its place in the ring, or none.
#[derive(Clone, Copy)]
pub(crate) struct Span(u32);

impl Span {
    pub(crate) const NONE: Span = Span(u32::MAX);
    /// For keeping in an atomic.
    pub(crate) fn raw(self) -> u32 {
        self.0
    }
    pub(crate) fn from_raw(raw: u32) -> Span {
        Span(raw)
    }
}

struct Meter {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// The read-back buffer's bytes, mapped for good.
    mapped: usize,
    /// Ticks a second of the queue's clock.
    frequency: u64,
    next: u32,
    /// Pairs recorded and not read yet: place, kind, when recorded, and the
    /// title's Present count then (read under the lock, so it grows along
    /// the queue).
    pending: std::collections::VecDeque<(u32, Kind, std::time::Instant, u64)>,
    /// What the list of a pair mostly is ([`end_named`]), by place, until
    /// the pair is read.
    names: std::collections::HashMap<u32, String>,
    /// Since the last table: by name, the lists and their microseconds.
    by_name: std::collections::HashMap<String, (u64, u64)>,
    /// The same by pipeline ([`begin_named`]): the times it was bound and
    /// the microseconds until the next one was.
    by_pipeline: std::collections::HashMap<String, (u64, u64)>,
    /// Frames since the last table.
    frames: u64,
    /// With [`times`]: a title list's class ([`pass_class`]) by place, until
    /// the pair is read, and the totals since the last report.
    classes: std::collections::HashMap<u32, u8>,
    times: Times,
    /// What each place held when it was last read: a place the card has
    /// not written since (its list never ran) still holds that, and is
    /// not counted again.
    seen: Vec<(u64, u64)>,
}

// SAFETY: host objects (free-threaded) and a mapping only read, behind a lock.
unsafe impl Send for Meter {}

static METER: Mutex<Option<Option<Meter>>> = Mutex::new(None);

/// Whether lists are timed.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("VICTORY_CARD_METER") {
        Some(v) => v != "0",
        // On in every build: two timestamps and a resolve a list.
        None => true,
    })
}

fn make() -> Option<Meter> {
    let host = crate::host::host()?;
    let device = &host.device;
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(PAIRS) * 16,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    // SAFETY: plain object creation; the buffer is mapped once and stays so.
    unsafe {
        device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: PAIRS * 2, NodeMask: 0 },
                &mut heap,
            )
            .ok()?;
        device
            .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            .ok()?;
        let (heap, back) = (heap?, back?);
        let mut mapped = std::ptr::null_mut();
        back.Map(0, None, Some(&mut mapped)).ok()?;
        let frequency = host.timestamp_frequency();
        if mapped.is_null() || frequency == 0 {
            return None;
        }
        tracing::info!(
            "the card's time is measured by kind of list, a timestamp where each list begins and ends (VICTORY_CARD_METER=0: not)"
        );
        Some(Meter {
            heap,
            back,
            mapped: mapped as usize,
            frequency,
            next: 0,
            pending: Default::default(),
            names: Default::default(),
            by_name: Default::default(),
            by_pipeline: Default::default(),
            frames: 0,
            classes: Default::default(),
            times: Times::default(),
            seen: vec![(0, 0); PAIRS as usize],
        })
    }
}

/// For the frame-rate line, over `frames` frames: the card's time per frame
/// by kind of list, as read since the last line (of the frames a moment ago,
/// see the module's notes).
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let [sync_us, syncs, check_us, checks, lists_us, lists] =
        [0, 1, 2, 3, 4, 5].map(|i| crate::host::take(&TOTALS[i], &TAKEN[i]));
    let ms = |us: u64| us as f64 / 1e3 / frames;
    tracing::info!(
        "the card's time per frame by kind of list (card meter, read a second after the frames): {:.1} ms in the title's \
         {:.0} lists and our present copies, {:.1} ms in {:.0} of our lists that bring the card's copies up to date, \
         {:.1} ms in {:.0} of our compare lists",
        ms(lists_us),
        lists as f64 / frames,
        ms(sync_us),
        syncs as f64 / frames,
        ms(check_us),
        checks as f64 / frames
    );
}

/// A list of `kind` begins here: the first timestamp of a pair.
pub(crate) fn begin(list: &ID3D12GraphicsCommandList, kind: Kind) -> Span {
    if !on() || matches!(kind, Kind::Own(_)) && !times() {
        return Span::NONE;
    }
    let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = meter.get_or_insert_with(make) else {
        return Span::NONE;
    };
    // The ring must not come round to pairs that were not read yet.
    if m.pending.len() as u32 >= PAIRS - 64 {
        return Span::NONE;
    }
    let pair = m.next;
    m.next = (m.next + 1) % PAIRS;
    m.pending.push_back((pair, kind, std::time::Instant::now(), crate::queue::presented()));
    // SAFETY: an open list and our query heap.
    unsafe { list.EndQuery(&m.heap, D3D12_QUERY_TYPE_TIMESTAMP, pair * 2) };
    Span(pair)
}

/// The list ends here: the pair's second timestamp, and both go to the
/// read-back buffer when the card has run the list.
pub(crate) fn end(list: &ID3D12GraphicsCommandList, span: Span) {
    if span.0 == u32::MAX {
        return;
    }
    let meter = METER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Some(m)) = meter.as_ref() else {
        return;
    };
    // SAFETY: an open list, our heap and our read-back buffer, the pair's
    // own sixteen bytes of it.
    unsafe {
        list.EndQuery(&m.heap, D3D12_QUERY_TYPE_TIMESTAMP, span.0 * 2 + 1);
        list.ResolveQueryData(&m.heap, D3D12_QUERY_TYPE_TIMESTAMP, span.0 * 2, 2, &m.back, u64::from(span.0) * 16);
    }
}

/// Whether the card's time is also measured pipeline by pipeline inside the
/// title's lists (`VICTORY_CARD_METER_PIPELINES=1`; off by default: two
/// more queries and a resolve at every change of pipeline).
pub(crate) fn pipelines() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on() && std::env::var_os("VICTORY_CARD_METER_PIPELINES").is_some_and(|v| v == "1"))
}

/// The pipeline `name` is bound on `list` here: the first timestamp of a
/// pair that [`end`] closes where the next pipeline is bound or the list
/// ends. What the card does between the two (the draws or dispatches of
/// that pipeline, and what the layer records around them) is that
/// pipeline's time in the table.
pub(crate) fn begin_named(list: &ID3D12GraphicsCommandList, name: &str) -> Span {
    let span = begin(list, Kind::Pipeline);
    if span.0 != u32::MAX {
        let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(Some(m)) = meter.as_mut() {
            m.names.insert(span.0, name.to_owned());
        }
    }
    span
}

/// [`end`] for one of the title's lists, with what it mostly is: the
/// pipelines it binds (`names`, in order, as the list keeps them). Every
/// 256 frames the card's time is logged by that name: which of the title's
/// passes the card's time goes to, in a run like any other (the timing run
/// that names every command sends each list alone and needs the
/// device-removed notes).
pub(crate) fn end_named(list: &ID3D12GraphicsCommandList, span: Span, names: &std::collections::BTreeSet<String>) {
    if span.0 == u32::MAX {
        return;
    }
    end(list, span);
    let name = name_of(names);
    let class = times().then(|| pass_class(names) as u8);
    let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(Some(m)) = meter.as_mut() {
        m.names.insert(span.0, name);
        if let Some(class) = class {
            m.classes.insert(span.0, class);
        }
    }
}

/// A list's name in the table: how many pipelines it binds and the first
/// two of them (the set is in the order of the names, so a pass has the
/// same name every frame).
fn name_of(names: &std::collections::BTreeSet<String>) -> String {
    let short = |n: &String| n.chars().take(60).collect::<String>();
    let mut first = names.iter();
    match (first.next(), first.next()) {
        (None, _) => "no pipeline (copies, clears, barriers)".to_string(),
        (Some(a), None) => format!("1 pipeline: {}", short(a)),
        (Some(a), Some(b)) => format!("{} pipelines: {} / {}", names.len(), short(a), short(b)),
    }
}

/// `VICTORY_CARD_TIMES`'s report of `t`, per frame of its frames.
fn report(t: &Times) {
    let frames = t.frames.max(1) as f64;
    let ms = |us: u64| us as f64 / 1e3 / frames;
    let [sync_us, _, check_us, _, _, _] = totals_since();
    let titled: u64 = t.pass.iter().map(|p| p.0).sum();
    tracing::info!(
        "card times by class, ms per frame over {:.0} frames (VICTORY_CARD_TIMES; the card's clock, read a second late): \
         busy {:.1} (the union of every timed list; {:.1} from the first timed list to the last of each read, the rest idle \
         or untimed), title's lists {:.1}, preludes {:.1}, sends and rehash {:.1}, compares {:.1}; inside the title's lists \
         DLSS {:.1}",
        frames,
        ms(t.busy),
        ms(t.spanned),
        ms(titled),
        ms(t.own[Own::Prelude as usize].0),
        ms(sync_us),
        ms(check_us),
        ms(t.own[Own::Dlss as usize].0),
    );
    for (i, name) in PASS_NAMES.iter().enumerate() {
        let (us, n) = t.pass[i];
        tracing::info!("  card times: title's lists, {name}: {:6.2} ms a frame in {:6.1} lists", ms(us), n as f64 / frames);
    }
    for (i, name) in OWN_NAMES.iter().enumerate() {
        let (us, n) = t.own[i];
        tracing::info!("  card times: {name}: {:6.2} ms a frame in {:6.1}", ms(us), n as f64 / frames);
    }
}

/// [`TOTALS`] (sync, check, lists: microseconds and lists) since the last
/// [`report`], whatever the frame-rate line took.
fn totals_since() -> [u64; 6] {
    static LAST: Mutex<[u64; 6]> = Mutex::new([0; 6]);
    let (now, _) = totals();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let out = std::array::from_fn(|i| now[i].saturating_sub(last[i]));
    *last = now;
    out
}

/// Microseconds between two timestamps of a clock of `frequency` ticks a
/// second; 0 if the second is not after the first (a pair the card has not
/// written, or a list that never ran).
fn micros(begin: u64, end: u64, frequency: u64) -> u64 {
    if end <= begin || frequency == 0 {
        return 0;
    }
    ((end - begin) as u128 * 1_000_000 / frequency as u128).min(10_000_000) as u64
}

/// The pairs recorded long enough ago are read and added to the totals the
/// frame-rate line prints ([`line`]). Called once a frame.
pub(crate) fn collect() {
    if !on() {
        return;
    }
    let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Some(m)) = meter.as_mut() else {
        return;
    };
    let now = std::time::Instant::now();
    let timing = times();
    let mut spans: Vec<(u64, u64)> = Vec::new();
    // The windows' report, once the meter's lock is let go.
    let mut hot = None;
    while let Some(&(pair, kind, at, _)) = m.pending.front() {
        if now.duration_since(at) < AFTER {
            break;
        }
        m.pending.pop_front();
        // SAFETY: the pair's sixteen bytes of the mapped read-back buffer;
        // the card wrote them long ago or never.
        let (begin, end) = unsafe {
            let p = (m.mapped as *const u64).add(pair as usize * 2);
            (p.read_volatile(), p.add(1).read_volatile())
        };
        if std::mem::replace(&mut m.seen[pair as usize], (begin, end)) == (begin, end) {
            continue;
        }
        let us = micros(begin, end, m.frequency);
        if timing && !matches!(kind, Kind::Pipeline) && us > 0 {
            spans.push((begin, end));
        }
        match kind {
            Kind::Sync => {
                TOTALS[0].fetch_add(us, Relaxed);
                TOTALS[1].fetch_add(1, Relaxed);
            }
            Kind::Check => {
                TOTALS[2].fetch_add(us, Relaxed);
                TOTALS[3].fetch_add(1, Relaxed);
            }
            Kind::Own(own) => {
                let e = &mut m.times.own[own as usize];
                e.0 += us;
                e.1 += 1;
            }
            Kind::Lists => {
                TOTALS[4].fetch_add(us, Relaxed);
                TOTALS[5].fetch_add(1, Relaxed);
                if let Some(class) = m.classes.remove(&pair) {
                    let e = &mut m.times.pass[usize::from(class).min(4)];
                    e.0 += us;
                    e.1 += 1;
                }
                if let Some(name) = m.names.remove(&pair) {
                    let e = m.by_name.entry(name).or_insert((0, 0));
                    e.0 += 1;
                    e.1 += us;
                }
            }
            Kind::Pipeline => {
                if let Some(name) = m.names.remove(&pair) {
                    let e = m.by_pipeline.entry(name).or_insert((0, 0));
                    e.0 += 1;
                    e.1 += us;
                }
            }
        }
    }
    let upto = m.pending.front().map_or_else(crate::queue::presented, |&(.., present)| present);
    READ_UPTO.store(upto, Relaxed);
    if timing {
        let (busy, spanned) = union_ticks(&mut spans);
        m.times.busy += micros(0, busy, m.frequency);
        m.times.spanned += micros(0, spanned, m.frequency);
        m.times.frames += 1;
        if m.times.frames >= 600 {
            let t = std::mem::take(&mut m.times);
            report(&t);
            hot = Some(t.frames as f64);
        }
    }
    m.frames += 1;
    if m.frames >= 256 {
        let frames = m.frames as f64;
        let mut table: Vec<(String, (u64, u64))> = m.by_name.drain().collect();
        table.sort_by_key(|&(_, (_, us))| std::cmp::Reverse(us));
        let all: u64 = table.iter().map(|&(_, (_, us))| us).sum();
        tracing::info!(
            "card time of the title's lists by what they bind, per frame over {} frames: {:.1} ms in {:.0} lists of {} kinds; the largest follow",
            m.frames,
            all as f64 / 1e3 / frames,
            table.iter().map(|&(_, (n, _))| n).sum::<u64>() as f64 / frames,
            table.len()
        );
        for (name, (n, us)) in table.into_iter().take(24) {
            tracing::info!("  card {:6.2} ms a frame in {:5.1} lists: {name}", us as f64 / 1e3 / frames, n as f64 / frames);
        }
        if !m.by_pipeline.is_empty() {
            let mut table: Vec<(String, (u64, u64))> = m.by_pipeline.drain().collect();
            table.sort_by_key(|&(_, (_, us))| std::cmp::Reverse(us));
            let all: u64 = table.iter().map(|&(_, (_, us))| us).sum();
            tracing::info!(
                "card time by pipeline (from where it is bound to where the next is), per frame over {} frames: {:.1} ms in {:.0} bindings of {} pipelines; the largest follow",
                m.frames,
                all as f64 / 1e3 / frames,
                table.iter().map(|&(_, (n, _))| n).sum::<u64>() as f64 / frames,
                table.len()
            );
            for (name, (n, us)) in table.into_iter().take(48) {
                tracing::info!(
                    "  pipeline {:6.2} ms a frame in {:6.1} bindings ({:7.1} us each): {name}",
                    us as f64 / 1e3 / frames,
                    n as f64 / frames,
                    us as f64 / n.max(1) as f64
                );
            }
        }
        m.frames = 0;
    }
    drop(meter);
    if let Some(frames) = hot {
        crate::shadow::hot_windows_report(frames);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_is_named_by_the_pipelines_it_binds() {
        let mut names = std::collections::BTreeSet::new();
        assert_eq!(name_of(&names), "no pipeline (copies, clears, barriers)");
        names.insert("compute CS_Blur".to_string());
        assert_eq!(name_of(&names), "1 pipeline: compute CS_Blur");
        names.insert("mesh VS_A, pixel PS_B".to_string());
        names.insert("a".repeat(100));
        assert_eq!(name_of(&names), format!("3 pipelines: {} / compute CS_Blur", "a".repeat(60)));
    }

    #[test]
    fn title_lists_are_classed_by_what_they_bind() {
        let set = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(pass_class(&set(&[])), 4);
        assert_eq!(pass_class(&set(&["[compute 3b47]", "[compute 9146]"])), 0);
        assert_eq!(pass_class(&set(&["[vertex 1d7b, pixel 2b4c]"])), 1);
        assert_eq!(pass_class(&set(&["[mesh 090e, pixel 823f]", "[vertex 1d7b, pixel 2b4c]"])), 2);
        assert_eq!(pass_class(&set(&["[compute 5c62]", "[mesh 04b9, pixel 1af4]"])), 3);
        assert_eq!(pass_class(&set(&["[compute 5c62]", "[vertex 1d7b, pixel 2b4c]"])), 3);
    }

    #[test]
    fn the_union_counts_overlaps_once() {
        let mut none: Vec<(u64, u64)> = Vec::new();
        assert_eq!(union_ticks(&mut none), (0, 0));
        // Apart, touching, nested, overlapping; a pair never written (0 long) left out.
        let mut spans = vec![(50, 60), (0, 10), (10, 20), (12, 15), (18, 30), (70, 70)];
        assert_eq!(union_ticks(&mut spans), (40, 60));
        let mut one = vec![(5, 9)];
        assert_eq!(union_ticks(&mut one), (4, 4));
    }

    #[test]
    fn a_pairs_length_is_in_microseconds_of_the_queues_clock() {
        assert_eq!(micros(1_000, 11_000, 10_000_000), 1_000);
        assert_eq!(micros(0, 25_000_000, 25_000_000), 1_000_000);
        // Not written, or the wrong way round: nothing.
        assert_eq!(micros(5, 5, 1_000), 0);
        assert_eq!(micros(9, 5, 1_000), 0);
        assert_eq!(micros(1, 2, 0), 0);
        // A stale second stamp from the ring's last round cannot add hours.
        assert_eq!(micros(1, u64::MAX, 1), 10_000_000);
    }
}
