#pragma once

#include <d3d12.h>

namespace framewarp_capture
{
	inline bool copy_format_compatible(DXGI_FORMAT source, DXGI_FORMAT destination)
	{
		if (source == destination) return true;
		switch (source)
		{
		case DXGI_FORMAT_R8G8B8A8_TYPELESS: return destination == DXGI_FORMAT_R8G8B8A8_UNORM;
		case DXGI_FORMAT_B8G8R8A8_TYPELESS: return destination == DXGI_FORMAT_B8G8R8A8_UNORM;
		case DXGI_FORMAT_R10G10B10A2_TYPELESS: return destination == DXGI_FORMAT_R10G10B10A2_UNORM;
		case DXGI_FORMAT_R16G16B16A16_TYPELESS: return destination == DXGI_FORMAT_R16G16B16A16_FLOAT;
		case DXGI_FORMAT_R32_TYPELESS:
		case DXGI_FORMAT_D32_FLOAT: return destination == DXGI_FORMAT_R32_FLOAT;
		case DXGI_FORMAT_R16_TYPELESS:
		case DXGI_FORMAT_D16_UNORM: return destination == DXGI_FORMAT_R16_UNORM;
		default: return false;
		}
	}

	inline bool copy_desc_compatible(const D3D12_RESOURCE_DESC &source, const D3D12_RESOURCE_DESC &destination)
	{
		return source.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
			destination.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
			source.Width == destination.Width && source.Height == destination.Height &&
			source.DepthOrArraySize == destination.DepthOrArraySize &&
			source.MipLevels == destination.MipLevels &&
			source.SampleDesc.Count == destination.SampleDesc.Count &&
			source.SampleDesc.Quality == destination.SampleDesc.Quality &&
			copy_format_compatible(source.Format, destination.Format);
	}
}
