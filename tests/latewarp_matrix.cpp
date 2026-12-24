#include "latewarp.h"
#include <cassert>
#include <cmath>
#include <cstdarg>
#include <cstdio>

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

int main()
{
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

	puts("PASS NGX camera matrix buffer: identity, row-vector translation, and inverse consistency");
	return 0;
}
