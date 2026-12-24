// Conservative discovery of isolated, transparent-cleared UI render targets.
// A candidate is diagnostic only until its pixel semantics are verified from a capture.
#pragma once
#include <cstdint>

namespace ui_layer_candidate {

struct State {
    std::uint64_t target = 0;
    std::uint32_t alpha_draws = 0;
    bool transparent_clear = false;
    bool rejected = false;
};

inline void observe_clear(State &state, std::uint64_t target, bool full_clear, bool transparent)
{
    state = {};
    if (target != 0 && full_clear && transparent) {
        state.target = target;
        state.transparent_clear = true;
    }
}

inline void observe_draw(State &state, std::uint64_t target, bool alpha_blended,
                         bool depth_state_known, bool depth_enabled,
                         bool single_render_target, bool no_depth_target)
{
    if (!state.transparent_clear || state.rejected)
        return;
    if (target == 0 || target != state.target || !depth_state_known || depth_enabled ||
        !single_render_target || !no_depth_target || !alpha_blended) {
        state.rejected = true;
        return;
    }
    if (state.alpha_draws < 1024)
        ++state.alpha_draws;
}

inline bool is_candidate(const State &state)
{
    // Require several consistent alpha draws to avoid treating a transient
    // transparent intermediate as the game's dedicated HUD layer.
    return state.transparent_clear && !state.rejected && state.target != 0 && state.alpha_draws >= 4;
}

} // namespace ui_layer_candidate
