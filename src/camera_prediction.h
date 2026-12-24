#pragma once

#include <cmath>

// Applies a small, calibrated camera-space rotation to a row-major 4x4
// world-to-view matrix. The rotation vector uses the same relative-matrix
// convention as camera_rotation_delta (previous^T * current).
inline bool apply_camera_rotation_delta(const float view[16], const double rotation[3], float out[16])
{
	if (view == nullptr || rotation == nullptr || out == nullptr)
		return false;
	const double x = rotation[0], y = rotation[1], z = rotation[2];
	if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
		return false;
	const double angle2 = x * x + y * y + z * z;
	if (!std::isfinite(angle2) || angle2 > 0.25)
		return false;

	double delta[16] = {};
	for (int i = 0; i < 16; ++i)
		delta[i] = (i % 5) == 0 ? 1.0 : 0.0;
	if (angle2 > 1.0e-16)
	{
		const double angle = std::sqrt(angle2);
		const double s = std::sin(angle) / angle;
		const double t = (1.0 - std::cos(angle)) / angle2;
		delta[0] = 1.0 - t * (y * y + z * z);
		delta[1] = t * x * y - s * z;
		delta[2] = t * x * z + s * y;
		delta[4] = t * x * y + s * z;
		delta[5] = 1.0 - t * (x * x + z * z);
		delta[6] = t * y * z - s * x;
		delta[8] = t * x * z - s * y;
		delta[9] = t * y * z + s * x;
		delta[10] = 1.0 - t * (x * x + y * y);
	}

	float result[16] = {};
	for (int row = 0; row < 4; ++row)
		for (int col = 0; col < 4; ++col)
		{
			double value = 0.0;
			for (int k = 0; k < 4; ++k)
				value += static_cast<double>(view[row * 4 + k]) * delta[k * 4 + col];
			if (!std::isfinite(value) || std::fabs(value) > 1.0e7)
				return false;
			result[row * 4 + col] = static_cast<float>(value);
		}
	for (int i = 0; i < 16; ++i)
		out[i] = result[i];
	return true;
}
