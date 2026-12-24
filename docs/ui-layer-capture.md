# Experimental transparent UI-layer discovery

The optional marker `framewarp-ui-layer-discovery.on` enables additional D3D12 UI-layer diagnostics alongside `framewarp-capture-discovery.on`.

The detector only records a candidate after a full transparent-black clear, at least four alpha-blended draws, a known depth-disabled pipeline, exactly one colour render target, and no depth target. At present it further requires the resource to match the present backbuffer dimensions, use a supported alpha-bearing texture format, belong to the game's D3D12 device, have been submitted on the present queue recently, and have a known shader-resource state on that queue.

A candidate is written to `framewarp-trace.csv` as `UI_LAYER_CANDIDATE` when tracing is enabled. Rejected or absent candidates are recorded as `UI_LAYER_REJECT`. These checks are conservative heuristics, not proof that the texture contains the final premultiplied UI layer. **The candidate is diagnostic-only: it is not copied, passed to NGX, or used for presentation.** The next stage must validate the actual pixels and alpha convention before connecting the optional NGX `Latewarp.Backbuffer` / `Latewarp.UIColorAlpha` pair.

This marker adds draw/clear tracking overhead. Leave it absent during normal play. The existing capture path remains independently opt-in through `framewarp-capture-discovery.on`.
