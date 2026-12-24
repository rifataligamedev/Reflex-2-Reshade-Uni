# Experimental generic NGX capture

This work is an experimental D3D12 capture path for NVIDIA NGX Latewarp (Feature 15). It is separate from the established Cyberpunk/Streamline path and is **not a supported gameplay feature yet**.

## Current pipeline

When the opt-in discovery marker is present, the add-on:

1. Tracks scene colour/depth targets and camera constant-buffer candidates.
2. Retains native D3D12 resources and rejects stale, mismatched or unknown resource states.
3. Watches draw calls for a scene overwrite followed by a depth-disabled alpha HUD draw.
4. Copies the scene colour immediately before that HUD draw, on the game's command list.
5. Records the queue identity from ReShade's pre-submission `execute_command_list` event; the present callback consumes that association after the game's frame commands have been submitted.
6. At present, copies the matched depth resource on a dedicated direct command list and evaluates NGX with the captured colour, depth and paired camera matrices.
7. Uses a GPU fence to avoid reusing the capture slot while work is still in flight. It does not CPU-wait for the GPU.
8. Serializes access to shared capture resources, but draw/present callbacks use a non-blocking lock: if another capture operation owns the resources, that frame is skipped instead of stalling the game thread.
9. Checks texture dimensions, array/mip/sample layout and supported copy-format compatibility before issuing D3D12 copies.

After the off-screen NGX probe succeeds once, repeated evaluations stop to avoid unnecessary per-frame GPU work. Failed probes retry at most once per second. A one-shot dump request forces a fresh evaluation.

The NGX output is currently an off-screen probe. **It is never presented to the game window.** An accepted NGX evaluation proves only that the runtime accepted the supplied resources and parameters; it does not prove the image is visually correct.

## Opt-in files

Place marker files beside the add-on DLL:

- `framewarp-capture-discovery.on` — enables generic resource/draw discovery and the experimental capture path. Draw-level discovery can add overhead.
- `framewarp-trace.on` — writes diagnostic rows to `framewarp-trace.csv`.
- `framewarp-depth-inverted.on` — explicitly tells the probe to treat depth as inverted/reversed. Without it, normal depth is used.
- `framewarp-capture-dump.on` — requests a one-shot asynchronous readback of the next accepted colour/depth capture and, if NGX accepts the evaluation, its off-screen output. The files are written beside the add-on after the GPU fence completes.
- `framewarp-capture-scene-fallback.on` — if no valid pre-HUD copy exists, allows an opt-in copy from a fresh non-backbuffer scene target at present time, but only when that target was recently submitted on the same direct queue used for present. This may already contain HUD/UI; it is **not guaranteed HUD-less**. Enable `framewarp-capture-dump.on` as well to inspect the result. This fallback remains diagnostic-only and is never presented.

The dump creates `framewarp-capture-colour.raw`, `framewarp-capture-depth.raw`, optional `framewarp-capture-output.raw`, and `framewarp-capture.txt` metadata. Rows are tightly packed; use the recorded dimensions, DXGI formats and row-byte values to interpret the raw files. It overwrites the previous dump. File writing happens on a later present and may cause a one-time hitch; remove the marker after the dump.

Convert the raw files into viewable PNGs with the included standard-library-only inspector:

```powershell
python tools/inspect_capture_dump.py "[folder containing the dump]"
```

It creates colour, depth and (when available) NGX output PNGs. Floating-point colour uses a simple display tone map for inspection, not a color-managed HDR conversion. The Windows CI also runs synthetic conversion tests.

Depth orientation is **not automatically detected**. Do not enable the inverted marker merely because a game uses D3D12 or a particular depth format. Establish the correct mode from a known scene/game-specific evidence first.

## Reading the trace

The trace uses microsecond timestamps followed by event fields. Capture-related rows include:

- `CAPTURE,REJECT,...` — why a candidate was rejected.
- `CAPTURE,PREDICTION_ACCEPT,...` — a calibrated mouse-to-camera correction was accepted by the local validation gates.
- `CAPTURE,DEPTH_MODE,...` — selected depth orientation.
- `CAPTURE,GPU_CAPTURE_SUBMITTED,...` — the capture command list was executed and its queue fence was signalled.
- `CAPTURE,NGX_EVALUATE,...` — the off-screen NGX evaluation result.

A submitted capture is not necessarily a successful NGX evaluation. An NGX evaluation success is not proof of correct depth, camera semantics, HUD alignment, visual quality or presentation.

## Current limitations

- D3D12 only; the game queue must be a direct queue.
- Colour/depth formats, dimensions, resource states and freshness are deliberately checked strictly. Unsupported or ambiguous candidates are skipped.
- The selected scene target must match the current swapchain backbuffer dimensions. Lower-resolution internal render targets are rejected rather than passed to NGX as if they were present-sized images.
- HUD detection currently recognises a limited alpha-blend pattern and requires a known depth-disabled pipeline state. Games with different HUD composition may not be detected.
- The scene-source fallback is disabled by default and cannot prove HUD separation. Treat its NGX output as contaminated until the dump confirms otherwise.
- Same-queue submission matching is a safety filter, not full multi-queue fence tracking. If the game's scene target is produced asynchronously on another queue, the fallback is rejected unless the game also submits it on the present queue.
- The camera matrix pairing and mouse calibration are generic heuristics. They still need validation against real game captures.
- Enhanced-barrier state tracking and broad multi-queue synchronization are not complete.
- Depth inversion is a manual opt-in, not an inferred property.
- The optional one-shot dump is diagnostic only; it does not change presentation. Frame presentation remains disabled.

## Validation plan

Before enabling presentation, validate a real game capture in this order:

1. Confirm the trace shows a fresh matched colour/depth pair and a pre-HUD copy on the same game queue.
2. Confirm depth encoding, dimensions and normal/inverted orientation against known scene geometry.
3. Verify view/projection matrix convention and camera-to-input calibration using recorded camera changes.
4. Compare the off-screen NGX result against the original frame for alignment, disocclusion and HUD contamination.
5. Only then design and test a safe presentation path, including command-list state restoration and swapchain timing.

Do not interpret a green Windows CI build or an `NGX_EVALUATE` success row as in-game Reflex 2 support.
