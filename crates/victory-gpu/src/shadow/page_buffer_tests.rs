//! `VICTORY_PAGE_BUFFERS` through the real path of a submission: a copy with
//! two sides whose side for shaders is held page by page (`crate::pagebuf`)
//! is refreshed, read on the card, written on the card and landed.

use super::Shadow;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use windows::Win32::Graphics::Direct3D12::*;
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

const TILE: usize = 64 << 10;
const TILES: usize = 8;
const BYTES: usize = TILES * TILE;

/// The card's side of `shadow`, whole, as a copy out of it reads it after
/// `record` put its commands on the list; the list is submitted the way a
/// title's list is (the sends ahead of it, the compare and the landing
/// behind it) and waited for.
fn submit(host: &crate::host::Host, shadow: &Arc<Shadow>, readback: &ID3D12Resource, record: impl FnOnce(&crate::host::HostList), step: &str) -> Vec<u8> {
    let commands = host.new_list().expect("command list");
    shadow.refresh(&commands, shadow.start, BYTES as u64);
    record(&commands);
    // SAFETY: an open list; live buffers; states put back; everything is held until the list has run.
    unsafe {
        commands.list.ResourceBarrier(&[crate::host::transition(&shadow.buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        commands.list.CopyBufferRegion(readback, 0, &shadow.buffer, 0, BYTES as u64);
        commands.list.ResourceBarrier(&[crate::host::transition(&shadow.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
        commands.list.Close().unwrap();
        host.execute_sync_internal(&commands);
        host.device.GetDeviceRemovedReason().unwrap_or_else(|e| panic!("{step}: the device is gone ({e})"));
        assert_eq!(host.log_messages(), None, "{step}");
        let mut mapped = std::ptr::null_mut();
        readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: BYTES }), Some(&mut mapped)).unwrap();
        let out = std::slice::from_raw_parts(mapped.cast::<u8>(), BYTES).to_vec();
        readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        out
    }
}

fn first_difference(a: &[u8], b: &[u8]) -> Option<(usize, u8, u8)> {
    a.iter().zip(b).position(|(x, y)| x != y).map(|at| (at, a[at], b[at]))
}

#[test]
#[ignore = "on the adapter: run it by name with --ignored --nocapture"]
fn a_copy_held_page_by_page_is_title_memory_on_the_card() {
    let host = crate::host::host().expect("D3D12 host required");
    if crate::pagebuf::tier(&host.device) < 2 || !super::cards() || !host.card_ready() {
        eprintln!("no tiled resources of tier 2, or no copies with two sides; skipped");
        return;
    }
    // SAFETY: fresh zeroed pages of the test's own, freed at the end.
    let base = unsafe { VirtualAlloc(std::ptr::null(), BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    assert_ne!(base, 0);
    // SAFETY: the test's pages; no list is in the air between the submissions.
    let title = |at: usize, len: usize| unsafe { std::slice::from_raw_parts_mut((base + at) as *mut u8, len) };
    let (staging, data) = host.shared_buffer(BYTES as u64).expect("the CPU's side");
    let (buffer, paged) = crate::pagebuf::make_on(&host.device, BYTES as u64).expect("a reserved buffer");
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, base as u64, BYTES as u64);
    shadow.card = Some(super::Card {
        staging: super::CardCpu::Shared(staging),
        before: Default::default(),
        before_lock: Default::default(),
        dirty: Default::default(),
        sent: Default::default(),
        touched: Default::default(),
        me: Default::default(),
        nomirror: Default::default(),
        size: BYTES as u64,
        arena: super::Arena::No,
        system: true,
        paged: Some(paged.clone()),
        seen: None,
        onepass: Default::default(),
    });
    let shadow = Arc::new(shadow);
    super::carded(&shadow);
    let readback = host.read_back_buffer(BYTES as u64).expect("readback");
    let given = || paged.bytes().0 / TILE as u64;

    // 1. Title memory of zeros: nothing gets memory, the card reads zeros.
    let card = submit(host, &shadow, &readback, |_| {}, "all zeros");
    assert_eq!(first_difference(&card, title(0, BYTES)), None, "all zeros");
    assert_eq!(given(), 0, "a buffer of zeros takes no memory");

    // 2. The CPU writes into tiles 1 and 5: those two get memory.
    for (i, b) in title(TILE + 100, 3000).iter_mut().enumerate() {
        *b = (i * 7 + 1) as u8;
    }
    title(5 * TILE + TILE - 4, 4).copy_from_slice(&[1, 2, 3, 4]);
    let card = submit(host, &shadow, &readback, |_| {}, "tiles 1 and 5");
    assert_eq!(first_difference(&card, title(0, BYTES)), None, "tiles 1 and 5 written by the CPU");
    assert_eq!(given(), 2);

    // 3. A write across the border of tiles 2 and 3, and a change in tile 1.
    title(3 * TILE - 2, 4).copy_from_slice(&[9, 8, 7, 6]);
    title(TILE + 100, 4).copy_from_slice(&[0, 0, 0, 0]);
    let card = submit(host, &shadow, &readback, |_| {}, "tiles 2 and 3");
    assert_eq!(first_difference(&card, title(0, BYTES)), None, "tiles 2 and 3 written by the CPU");
    assert_eq!(given(), 4);

    // 4. The card writes 256 bytes into tile 6, which has no memory, and
    // into tile 1, which has: both are on the card after the list, and in
    // title memory once it has landed.
    let (upload, upload_data) = host.upload_buffer(512).expect("what the card writes");
    // SAFETY: the mapping of 512 bytes.
    unsafe {
        for i in 0..512 {
            upload_data.add(i).write((i as u8) | 0x80);
        }
    }
    let (in_six, in_one) = (6 * TILE + 4096, TILE + 8192);
    let card = submit(
        host,
        &shadow,
        &readback,
        |commands| {
            shadow.gpu_writes(commands, (base + in_six) as u64, 256);
            shadow.gpu_writes(commands, (base + in_one) as u64, 256);
            // SAFETY: an open list; the ranges lie in the buffers.
            unsafe {
                commands.list.ResourceBarrier(&[crate::host::transition(&shadow.buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
                commands.list.CopyBufferRegion(&shadow.buffer, in_six as u64, &upload, 0, 256);
                commands.list.CopyBufferRegion(&shadow.buffer, in_one as u64, &upload, 256, 256);
                commands.list.ResourceBarrier(&[crate::host::transition(&shadow.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
            }
        },
        "the card writes tiles 6 and 1",
    );
    let wrote: Vec<u8> = (0..512).map(|i| (i as u8) | 0x80).collect();
    assert_eq!(&card[in_six..in_six + 256], &wrote[..256], "the card's write where there was no memory");
    assert_eq!(&card[in_one..in_one + 256], &wrote[256..], "the card's write where there was memory");
    assert!(card[6 * TILE..in_six].iter().all(|&b| b == 0) && card[in_six + 256..7 * TILE].iter().all(|&b| b == 0), "the rest of the tile given for the write is zeros");
    assert_eq!(given(), 5);
    assert_eq!(title(in_six, 256), &wrote[..256], "landed in title memory, tile 6");
    assert_eq!(title(in_one, 256), &wrote[256..], "landed in title memory, tile 1");
    // (What the card holds is what title memory holds, everywhere.)
    assert_eq!(first_difference(&card, title(0, BYTES)), None, "after the landing");

    // 5. One more round with nothing new: still equal, tiles 0, 4 and 7
    // never got memory.
    let card = submit(host, &shadow, &readback, |_| {}, "the end");
    assert_eq!(first_difference(&card, title(0, BYTES)), None, "the end");
    assert_eq!(given(), 5);
    assert!(paged.written());
    eprintln!("{}", crate::pagebuf::line());
    let live = crate::pagebuf::STATS[0].load(Ordering::Relaxed);
    drop(shadow);
    let _ = live;
    // SAFETY: the test's pages; every list has run.
    unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
}
