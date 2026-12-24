// Adapted from xPoiler/Reshade-Asynchronous-Reprojection:
// src/addon/fourth_pattern.hpp, GPL-3.0-or-later.
// This small state machine identifies a HUD drawn directly over a back buffer:
// an overwriting scene draw, followed by the first alpha-blended draw.
// Changes for this project: none to the transition rules.
#pragma once
#include <cstdint>

namespace hud_capture_pattern {

struct State {
    std::uint8_t step = 0; // 0 idle, 1 scene written, 2 HUD copy taken, 3 copy invalidated
    std::uint64_t scene_pipeline = 0;
};

enum class Action { None, CaptureBeforeHud, InvalidateCapture };

inline Action observe(State &state, bool overwriting, bool alpha_blended, std::uint64_t pipeline) {
    if (overwriting) {
        if (state.step == 2) {
            if (pipeline == state.scene_pipeline) {
                state.step = 3;
                return Action::InvalidateCapture;
            }
            return Action::None;
        }
        if (state.step != 3) {
            state.step = 1;
            state.scene_pipeline = pipeline;
        }
        return Action::None;
    }
    if (alpha_blended && state.step == 1) {
        state.step = 2;
        return Action::CaptureBeforeHud;
    }
    return Action::None;
}

} // namespace hud_capture_pattern
