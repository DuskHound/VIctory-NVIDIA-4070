//! The title's longest time step a frame, raised (`VICTORY_MAX_STEP_MS`, 250 by
//! default; `0`: as the title has it). Build `1.0.2.1`.
//!
//! The title clamps the time its world moves on by in a frame: at 0x257f820
//! (`vminss xmm3, xmm2, xmm1`) the step is `min(max, the frame's time)`, `max`
//! read from a variable in `.data` at RVA 0x6c6fa4c, which holds 1/15 s (1/30 in
//! its 60 fps modes; the function at 0x402a770 sets it per mode from a table at
//! 0x6568448 or from a constant shared with some forty other sites). At 8 fps a
//! frame is 120 ms and the world moved on by 66.7 ms of it: the game ran at about
//! 55 % of real time, which players see as slow motion.
//!
//! A thread of its own looks at the variable every 100 ms and, while it holds one
//! of the title's own values (1/15 or 1/30 s), writes the asked maximum there; the
//! title setting it again is undone the same way. Anything else found there (a
//! build other than 1.0.2.1) is left alone and said once.
//!
//! Ported measurement (RTX 3050 laptop nightlog): the world runs at 4-15 fps in
//! real time instead of slow motion; stable, no crashes.

use std::sync::Once;

/// RVA of the variable in the title's `.data`.
const MAX_STEP_RVA: usize = 0x6c6_fa4c;
/// What the title puts there.
const TITLE_VALUES: [f32; 2] = [1.0 / 15.0, 1.0 / 30.0];

fn asked_ms() -> u32 {
    std::env::var("VICTORY_MAX_STEP_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250)
}

/// Starts the watch once the title's image is mapped at `base`.
pub(crate) fn start(base: usize) {
    let ms = asked_ms();
    if ms == 0 {
        return;
    }
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        let want = ms as f32 / 1000.0;
        let at = base + MAX_STEP_RVA;
        let _ = std::thread::Builder::new().name("victory-timestep".into()).spawn(move || {
            let mut said_other = false;
            let mut set = 0u32;
            loop {
                std::thread::sleep(std::time::Duration::from_millis(100));
                // SAFETY: an aligned f32 in the title's writable `.data`, mapped for
                // the whole run; the title reads it with a plain load.
                let ptr = at as *mut f32;
                let now = unsafe { ptr.read_volatile() };
                if now == want {
                    continue;
                }
                if TITLE_VALUES.iter().any(|v| (now - v).abs() < 1e-6) {
                    unsafe { ptr.write_volatile(want) };
                    set += 1;
                    if set <= 3 {
                        tracing::info!(was_ms = now * 1000.0, now_ms = ms, "the title's longest time step a frame raised (VICTORY_MAX_STEP_MS)");
                    }
                } else if !said_other {
                    said_other = true;
                    tracing::warn!(found = now, "the title's longest time step is not where build 1.0.2.1 has it: left alone");
                }
            }
        });
    });
}
