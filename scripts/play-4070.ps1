# RTX 4070 12 GB / driver 610.88 / 2560x1440 SDR — tuned run configuration.
#
# Why these values:
#  - 1080to1440: 1920x1080 internal, presented at 2560x1440. DLSS Quality maps that
#    to ~1706x960 internal, which is what this 12 GB card needs for steady 30 fps
#    with the world's ~5-7k draws/frame.
#  - DLSS Quality (not off): the title's own upscaler is the single biggest frame-time
#    cost; Streamline DLSS is measured at ~29 fps where the title's path was ~19.
#  - No frame generation for the PortWatch/Lab measurement (their rule: no FG).
#    Press F1 in game -> FRAME GENERATION -> 2X for a smoother personal play session;
#    RTX 4070 supports 2x DLSS FG (more needs an RTX 50).
#  - VICTORY_LOW_EARLY_MB=3200: reserve low-address memory up front (VIctory-NVIDIA
#    PR #88). Avoids the per-frame failed-arena search that stalls world entry.
#  - Visual options stay ON (ambient light 1.0, reflection estimate, water light):
#    the leader's defaults already fix the picture; do not trade visuals for FPS
#    until the 30 fps floor is proven.
#  - The leader's other speed switches are applied by play-nvidia.ps1 itself:
#    EARLY_DEPTH, TEXTURE_NO_WAIT, WC_NO_BACK, CARD_STEPS=2, INDIRECT_BATCH=2,
#    SPANS_QUICK, SYNC_FINE/IN_PLACE, HEAP_SYNC_FIRST/AT_SUBMIT, SLOT_EVICT.
#  - The title's 30 s watchdog is disarmed by the engine (+0x71b6340 quit flag),
#    so a long first-use pipeline build is not reported as a crash.
#
# Input: no keyboard override is set. CONTROLS stays at AUTO, so the connected
#        Xbox-compatible controller (slot 0) drives the game with its normal button
#        prompts. In F1, CONTROLS can be changed to GAMEPAD (XInput only) or
#        DUALSENSE (native Sony HID over USB/Bluetooth) if AUTO is not to your taste.
# In game: F1 = settings (DLSS / FRAME GENERATION / FRAME GEN TYPE / RAY TRACING /
#          FRAME RATE CAP / light estimates / speed switches), F3 = stats panel.
# RAY TRACING is off by default; the leader measures ~3 fps and a broken image with
# it on, so leave it off for the score, toggle it in F1 to inspect the effect.
param(
    [Parameter(Mandatory)][string]$Exe,
    [switch]$NoDlss,
    [switch]$FrameGen,
    [ValidateRange(2,2)][int]$FrameGenX = 2,
    [switch]$SeriesS,
    [string]$Log = ''
)

$root = Split-Path -Parent $PSScriptRoot
$script = Join-Path $PSScriptRoot 'play-nvidia.ps1'
$more = @{
    VICTORY_LOW_EARLY_MB = '3200'
    VICTORY_AMBIENT = '1'
    VICTORY_AMBIENT_SPECULAR = '1'
}
$args = @{
    Exe = $Exe
    Res = '1080to1440'
    Dlss = if ($NoDlss) { 'off' } else { 'quality' }
    FgType = 'dlss'
    NoMenu = $true
    More = $more
}
if ($SeriesS) { $args['SeriesS'] = $true }
if ($FrameGen) { $args['FrameGen'] = $true; $args['FrameGenX'] = $FrameGenX }

$line = "& '$script' -Exe '$Exe' -Res 1080to1440 -Dlss $($args.Dlss) -FgType dlss -NoMenu"
if ($FrameGen) { $line += " -FrameGen -FrameGenX $FrameGenX" }
$line += " -More @{VICTORY_LOW_EARLY_MB='3200';VICTORY_AMBIENT='1';VICTORY_AMBIENT_SPECULAR='1'}"
Write-Host "RTX 4070 tuned: $line"
& $script @args
