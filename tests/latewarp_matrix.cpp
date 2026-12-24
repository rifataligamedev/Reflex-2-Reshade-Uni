#include "latewarp.h"
#include "hud_capture_pattern.h"
#include "camera_prediction.h"
#include "d3d12_capture_validation.h"\n#include "ui_layer_candidate.h"
#include <cassert>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <limits>

void logf(const char *, ...)
{
}

static void identity(float m[16])
{
	for (int i = 0; i < 16; ++i)
		m[i] = (i % 5) == 0 ? 1.0f : 0.0f;
}

static void multiply(const float *a, const float *b, float *out)
{
	for (int row = 0; row < 4; ++row)
		for (int col = 0; col < 4; ++col)
		{
			out[row * 4 + col] = 0.0f;
			for (int k = 0; k < 4; ++k)
				out[row * 4 + col] += a[row * 4 + k] * b[k * 4 + col];
		}
}

static void assert_identity(const float *m)
{
	for (int row = 0; row < 4; ++row)
		for (int col = 0; col < 4; ++col)
			assert(std::fabs(m[row * 4 + col] - (row == col ? 1.0f : 0.0f)) < 1.0e-4f);
}

static void transform_point(const float *m, const float in[4], float out[4])
{
	for (int col = 0; col < 4; ++col)
	{
		out[col] = 0.0f;
		for (int row = 0; row < 4; ++row)
			out[col] += in[row] * m[row * 4 + col];
	}
}

static void make_perspective(float m[16], float x_scale, float y_scale, float near_z, float far_z)
{
	for (int i = 0; i < 16; ++i)
		m[i] = 0.0f;
	m[0] = x_scale;
	m[5] = y_scale;
	m[10] = far_z / (far_z - near_z);
	m[11] = 1.0f;
	m[14] = -near_z * far_z / (far_z - near_z);
}

static void assert_image_projection_consistency(const float *target_view, const float *target_projection,
	const float *rendered_view, const float *rendered_projection)
{
	float buffer[32] = {};
	Latewarp::buildMatrixBuffer(buffer, target_view, target_projection, rendered_view, rendered_projection);
	float target_vp[16] = {}, rendered_vp[16] = {};
	multiply(target_view, target_projection, target_vp);
	multiply(rendered_view, rendered_projection, rendered_vp);

	// A world point projected by the target camera, then mapped through M,
	// must land at the same clip-space position as direct rendered-camera projection.
	const float points[][4] = {
		{ -1.25f, 0.5f, 4.0f, 1.0f }, { 0.0f, 0.0f, 7.0f, 1.0f },
		{ 2.0f, -0.75f, 12.0f, 1.0f }, { 0.4f, 1.1f, 20.0f, 1.0f }
	};
	for (const auto &point : points)
	{
		float target_clip[4] = {}, mapped_clip[4] = {}, rendered_clip[4] = {};
		transform_point(target_vp, point, target_clip);
		transform_point(buffer, target_clip, mapped_clip);
		transform_point(rendered_vp, point, rendered_clip);
		for (int i = 0; i < 4; ++i)
			assert(std::fabs(mapped_clip[i] - rendered_clip[i]) < 2.0e-4f);
		assert(std::fabs(mapped_clip[3]) > 1.0e-5f);
		assert(std::fabs(rendered_clip[3]) > 1.0e-5f);
		assert(std::fabs(mapped_clip[0] / mapped_clip[3] - rendered_clip[0] / rendered_clip[3]) < 2.0e-4f);
		assert(std::fabs(mapped_clip[1] / mapped_clip[3] - rendered_clip[1] / rendered_clip[3]) < 2.0e-4f);
		assert(std::fabs(mapped_clip[2] / mapped_clip[3] - rendered_clip[2] / rendered_clip[3]) < 2.0e-4f);

		float restored_clip[4] = {};
		transform_point(buffer + 16, mapped_clip, restored_clip);
		for (int i = 0; i < 4; ++i)
			assert(std::fabs(restored_clip[i] - target_clip[i]) < 2.0e-4f);
	}
}

static void test_d3d12_capture_validation()
{
	D3D12_RESOURCE_DESC source = {};
	source.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	source.Width = 1920;
	source.Height = 1080;
	source.DepthOrArraySize = 1;
	source.MipLevels = 1;
	source.Format = DXGI_FORMAT_R8G8B8A8_TYPELESS;
	source.SampleDesc.Count = 1;
	D3D12_RESOURCE_DESC destination = source;
	destination.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
	assert(framewarp_capture::copy_desc_compatible(source, destination));
	assert(framewarp_capture::copy_desc_compatible(destination, destination));

	destination.Width++;
	assert(!framewarp_capture::copy_desc_compatible(source, destination));
	destination = source;
	destination.SampleDesc.Count = 4;
	assert(!framewarp_capture::copy_desc_compatible(source, destination));
	destination = source;
	destination.DepthOrArraySize = 2;
	assert(!framewarp_capture::copy_desc_compatible(source, destination));
	destination = source;
	destination.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
	assert(!framewarp_capture::copy_desc_compatible(source, destination));

	source.Format = DXGI_FORMAT_D32_FLOAT;
	destination = source;
	destination.Format = DXGI_FORMAT_R32_FLOAT;
	assert(framewarp_capture::copy_desc_compatible(source, destination));
}

static void test_camera_prediction_rotation()
{
	float view[16] = {};
	identity(view);
	view[12] = 2.0f;
	view[13] = 3.0f;
	view[14] = -4.0f;
	const double quarter_turn[3] = { 0.0, 0.0, 1.5707963267948966 };
	float predicted[16] = {};
	assert(apply_camera_rotation_delta(view, quarter_turn, predicted));
	assert(std::fabs(predicted[0]) < 1.0e-5f);
	assert(std::fabs(predicted[1] + 1.0f) < 1.0e-5f);
	assert(std::fabs(predicted[4] - 1.0f) < 1.0e-5f);
	assert(std::fabs(predicted[5]) < 1.0e-5f);
	// The translation row rotates with the basis, preserving the camera position.
	assert(std::fabs(predicted[12] - 3.0f) < 1.0e-5f);
	assert(std::fabs(predicted[13] + 2.0f) < 1.0e-5f);
	assert(std::fabs(predicted[14] + 4.0f) < 1.0e-5f);

	const double excessive[3] = { 0.6, 0.0, 0.0 };
	assert(!apply_camera_rotation_delta(view, excessive, predicted));
	const double mixed_rotation[3] = { 0.08, -0.11, 0.05 };
	assert(apply_camera_rotation_delta(view, mixed_rotation, predicted));
	// The rotation basis must remain orthonormal for a combined 3-axis update.
	for (int row = 0; row < 3; ++row)
		for (int other = 0; other < 3; ++other)
		{
			double dot = 0.0;
			for (int col = 0; col < 3; ++col)
				dot += static_cast<double>(predicted[row * 4 + col]) * predicted[other * 4 + col];
			assert(std::fabs(dot - (row == other ? 1.0 : 0.0)) < 1.0e-5);
		}
	// A zero prediction must leave every matrix element unchanged.
	const double no_rotation[3] = {};
	float unchanged[16] = {};
	assert(apply_camera_rotation_delta(view, no_rotation, unchanged));
	for (int i = 0; i < 16; ++i)
		assert(unchanged[i] == view[i]);
	const double invalid_rotation[3] = { std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0 };
	assert(!apply_camera_rotation_delta(view, invalid_rotation, predicted));
}

static void test_ui_layer_candidate()
{
    ui_layer_candidate::State state{};
    ui_layer_candidate::observe_clear(state, 100, true, true);
    assert(state.transparent_clear && state.target == 100 && !ui_layer_candidate::is_candidate(state));
    for (int i = 0; i < 4; ++i)
        ui_layer_candidate::observe_draw(state, 100, true, true, false, true, true);
    assert(ui_layer_candidate::is_candidate(state));

    ui_layer_candidate::observe_clear(state, 101, false, true);
    assert(!state.transparent_clear && !ui_layer_candidate::is_candidate(state));
    ui_layer_candidate::observe_clear(state, 102, true, false);
    for (int i = 0; i < 5; ++i)
        ui_layer_candidate::observe_draw(state, 102, true, true, false, true, true);
    assert(!ui_layer_candidate::is_candidate(state));

    ui_layer_candidate::observe_clear(state, 103, true, true);
    ui_layer_candidate::observe_draw(state, 103, true, true, false, false, true);
    for (int i = 0; i < 5; ++i)
        ui_layer_candidate::observe_draw(state, 103, true, true, false, true, true);
    assert(!ui_layer_candidate::is_candidate(state));

    ui_layer_candidate::observe_clear(state, 104, true, true);
    ui_layer_candidate::observe_draw(state, 104, true, false, false, true, true);
    for (int i = 0; i < 5; ++i)
        ui_layer_candidate::observe_draw(state, 104, true, true, false, true, true);
    assert(!ui_layer_candidate::is_candidate(state));

    ui_layer_candidate::observe_clear(state, 105, true, true);
    for (int i = 0; i < 4; ++i)
        ui_layer_candidate::observe_draw(state, 105, true, true, false, true, true);
    ui_layer_candidate::observe_draw(state, 106, true, true, false, true, true);
    assert(!ui_layer_candidate::is_candidate(state));
}

static void test_hud_capture_pattern()
{
    using hud_capture_pattern::Action;
    hud_capture_pattern::State state{};
    assert(hud_capture_pattern::observe(state, true, false, 11) == Action::None);
    assert(state.step == 1 && state.scene_pipeline == 11);
    assert(hud_capture_pattern::observe(state, false, true, 22) == Action::CaptureBeforeHud);
    assert(state.step == 2);
    // Any later overwrite may be a post-process pass, so the earlier copy is no longer trustworthy.
    assert(hud_capture_pattern::observe(state, true, false, 33) == Action::InvalidateCapture);
    assert(state.step == 3);
    assert(hud_capture_pattern::observe(state, false, true, 44) == Action::None);
    assert(state.step == 3);

    state = {};
    assert(hud_capture_pattern::observe(state, true, false, 55) == Action::None);
    assert(hud_capture_pattern::observe(state, false, true, 66) == Action::CaptureBeforeHud);
    assert(hud_capture_pattern::observe(state, false, true, 77) == Action::None);
}

int main()
{
	test_d3d12_capture_validation();
	test_ui_layer_candidate();

	float identity_matrix[16] = {};
	identity(identity_matrix);

	float buffer[32] = {};
	Latewarp::buildMatrixBuffer(buffer, identity_matrix, identity_matrix,
		identity_matrix, identity_matrix);
	assert_identity(buffer);
	assert_identity(buffer + 16);

	float translated[16] = {};
	identity(translated);
	translated[12] = 3.0f;
	translated[13] = -2.0f;
	translated[14] = 5.0f;
	Latewarp::buildMatrixBuffer(buffer, identity_matrix, identity_matrix,
		translated, identity_matrix);
	assert(std::fabs(buffer[12] - 3.0f) < 1.0e-4f);
	assert(std::fabs(buffer[13] + 2.0f) < 1.0e-4f);
	assert(std::fabs(buffer[14] - 5.0f) < 1.0e-4f);

	float product[16] = {};
	multiply(buffer, buffer + 16, product);
	assert_identity(product);

	float target[16] = {};
	identity(target);
	target[12] = -4.0f;
	target[13] = 1.0f;
	Latewarp::buildMatrixBuffer(buffer, target, identity_matrix,
		translated, identity_matrix);
	assert(std::fabs(buffer[12] - 7.0f) < 1.0e-4f);
	assert(std::fabs(buffer[13] + 3.0f) < 1.0e-4f);
	assert(std::fabs(buffer[14] - 5.0f) < 1.0e-4f);
	multiply(buffer, buffer + 16, product);
	assert_identity(product);

	float target_view[16] = {}, rendered_view[16] = {};
	identity(target_view);
	identity(rendered_view);
	target_view[12] = -0.35f;
	target_view[13] = 0.12f;
	rendered_view[12] = 0.2f;
	rendered_view[13] = -0.08f;
	float target_projection[16] = {}, rendered_projection[16] = {};
	make_perspective(target_projection, 1.25f, 1.7f, 0.1f, 100.0f);
	make_perspective(rendered_projection, 1.25f, 1.7f, 0.1f, 100.0f);
	assert_image_projection_consistency(target_view, target_projection, rendered_view, rendered_projection);

	// Different focal scales must also preserve the point mapping.
	make_perspective(rendered_projection, 1.1f, 1.55f, 0.1f, 100.0f);
	assert_image_projection_consistency(target_view, target_projection, rendered_view, rendered_projection);

	puts("PASS HUD capture, calibrated camera rotation, and NGX matrix reprojection");
	return 0;
}
