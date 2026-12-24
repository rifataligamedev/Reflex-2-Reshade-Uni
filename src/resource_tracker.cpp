// Resource tracking for generic NGX capture.
// Adapted from CyGPUInspector's ResourceTracker and device-context tracking approach.
// Copyright (C) 2026 Cyberalien. Licensed under GNU AGPL v3 or later.
// Original project: https://github.com/MrMybal/CyGPUInspector

#include "resource_tracker.hpp"
#include <algorithm>
#include <cstdio>
#include <utility>

namespace ngx_capture
{
	namespace
	{
		ResourceTracker g_tracker;

		bool HasUsage(reshade::api::resource_usage value, reshade::api::resource_usage flag)
		{
			return (static_cast<uint32_t>(value) & static_cast<uint32_t>(flag)) != 0;
		}
	}

	ResourceTracker &GetResourceTracker()
	{
		return g_tracker;
	}

	void ResourceTracker::Register(reshade::api::device *device, reshade::api::resource resource,
	                               const reshade::api::resource_desc &desc)
	{
		if (resource.handle == 0 || device == nullptr)
			return;

		ResourceInfo info = {};
		info.handle = resource.handle;
		info.is_texture = desc.type != reshade::api::resource_type::buffer;
		info.usage = static_cast<uint32_t>(desc.usage);
		info.is_render_target = HasUsage(desc.usage, reshade::api::resource_usage::render_target);
		info.is_depth_stencil = HasUsage(desc.usage, reshade::api::resource_usage::depth_stencil);
		if (info.is_texture)
		{
			info.format = static_cast<uint32_t>(desc.texture.format);
			info.width = desc.texture.width;
			info.height = desc.texture.height;
			info.depth_or_layers = desc.texture.depth_or_layers;
			info.mip_levels = desc.texture.levels;
			info.samples = desc.texture.samples;
		}
		else
		{
			info.buffer_size = desc.buffer.size;
		}

		std::lock_guard<std::mutex> lock(mutex_);
		resources_[ResourceKey{ device, resource.handle }] = info;
	}

	void ResourceTracker::Unregister(reshade::api::device *device, reshade::api::resource resource)
	{
		if (resource.handle == 0)
			return;
		std::lock_guard<std::mutex> lock(mutex_);
		resources_.erase(ResourceKey{ device, resource.handle });
		auto pending = pending_frame_draws_.find(device);
		if (pending != pending_frame_draws_.end())
			pending->second.erase(resource.handle);
		auto pending_reads = pending_frame_shader_reads_.find(device);
		if (pending_reads != pending_frame_shader_reads_.end())
			pending_reads->second.erase(resource.handle);
		for (auto it = views_.begin(); it != views_.end();)
			if (it->first.device == device && it->second.resource_handle == resource.handle)
				it = views_.erase(it);
			else
				++it;
		for (auto &entry : command_targets_)
		{
			const auto owner = command_owners_.find(entry.first);
			if (owner == command_owners_.end() || owner->second != device)
				continue;
			CommandTargets &targets = entry.second;
			for (uint64_t &target : targets.render_targets)
				if (target == resource.handle) target = 0;
			if (targets.depth_stencil == resource.handle) targets.depth_stencil = 0;
		}
		for (auto &entry : command_resource_states_)
		{
			const auto owner = command_owners_.find(entry.first);
			if (owner != command_owners_.end() && owner->second == device)
				entry.second.erase(resource.handle);
		}
	}

	void ResourceTracker::RegisterView(reshade::api::device *device, reshade::api::resource resource,
	                                   reshade::api::resource_usage usage_type,
	                                   const reshade::api::resource_view_desc &desc,
	                                   reshade::api::resource_view view)
	{
		if (device == nullptr || resource.handle == 0 || view.handle == 0)
			return;
		std::lock_guard<std::mutex> lock(mutex_);
		views_[ResourceKey{ device, view.handle }] = ResourceViewInfo{
			resource.handle, static_cast<uint32_t>(usage_type), static_cast<uint32_t>(desc.format) };
	}

	void ResourceTracker::UnregisterView(reshade::api::device *device, reshade::api::resource_view view)
	{
		if (device == nullptr || view.handle == 0)
			return;
		std::lock_guard<std::mutex> lock(mutex_);
		const ResourceKey key{ device, view.handle };
		const auto found = views_.find(key);
		if (found == views_.end())
			return;
		views_.erase(found);
		for (auto &entry : command_targets_)
		{
			const auto owner = command_owners_.find(entry.first);
			if (owner == command_owners_.end() || owner->second != device)
				continue;
			CommandTargets &targets = entry.second;
			for (size_t i = 0; i < targets.render_target_views.size(); ++i)
				if (targets.render_target_views[i] == view.handle) targets.render_targets[i] = 0;
			if (targets.depth_stencil_view == view.handle) targets.depth_stencil = 0;
		}
	}

	void ResourceTracker::LogFirstUse(ResourceInfo &info, bool depth_stencil)
	{
		bool &reported = depth_stencil ? info.seen_as_depth_stencil : info.seen_as_render_target;
		if (reported)
			return;
		reported = true;

		char message[256] = {};
		snprintf(message, sizeof(message),
			"Frame Warp: capture tracker found %s resource 0x%llX (%ux%u, resource format %u, view format %u, samples %u)",
			depth_stencil ? "depth/stencil" : "render-target",
			static_cast<unsigned long long>(info.handle), info.width, info.height, info.format,
			depth_stencil ? info.depth_stencil_view_format : info.render_target_view_format, info.samples);
		reshade::log::message(reshade::log::level::info, message);
	}

	uint64_t ResourceTracker::ResolveView(reshade::api::device *device,
	                                      reshade::api::resource_view view, bool depth_stencil)
	{
		if (device == nullptr || view.handle == 0)
			return 0;

		uint64_t resource_handle = 0;
		uint32_t view_format = 0;
		const auto view_it = views_.find(ResourceKey{ device, view.handle });
		if (view_it != views_.end())
		{
			resource_handle = view_it->second.resource_handle;
			view_format = view_it->second.format;
		}
		else
		{
			resource_handle = device->get_resource_from_view(view).handle;
			if (resource_handle != 0)
				view_format = static_cast<uint32_t>(device->get_resource_view_desc(view).format);
		}
		if (resource_handle == 0)
			return 0;

		auto it = resources_.find(ResourceKey{ device, resource_handle });
		if (it == resources_.end())
		{
			// Some resources may predate add-on registration. Recover their descriptor on demand.
			ResourceInfo info = {};
			info.handle = resource_handle;
			const reshade::api::resource_desc desc = device->get_resource_desc(reshade::api::resource{ resource_handle });
			info.is_texture = desc.type != reshade::api::resource_type::buffer;
			info.usage = static_cast<uint32_t>(desc.usage);
			info.is_render_target = HasUsage(desc.usage, reshade::api::resource_usage::render_target);
			info.is_depth_stencil = HasUsage(desc.usage, reshade::api::resource_usage::depth_stencil);
			if (info.is_texture)
			{
				info.format = static_cast<uint32_t>(desc.texture.format);
				info.width = desc.texture.width;
				info.height = desc.texture.height;
				info.depth_or_layers = desc.texture.depth_or_layers;
				info.mip_levels = desc.texture.levels;
				info.samples = desc.texture.samples;
			}
			else
				info.buffer_size = desc.buffer.size;
			it = resources_.emplace(ResourceKey{ device, resource_handle }, info).first;
		}

		if (depth_stencil)
		{
			it->second.is_depth_stencil = true;
			it->second.depth_stencil_view_format = view_format;
			LogFirstUse(it->second, true);
		}
		else
		{
			it->second.is_render_target = true;
			it->second.render_target_view_format = view_format;
			LogFirstUse(it->second, false);
		}
		return resource_handle;
	}

	void ResourceTracker::BindTargets(reshade::api::command_list *cmd, uint32_t count,
	                                  const reshade::api::resource_view *rtvs,
	                                  reshade::api::resource_view dsv)
	{
		if (cmd == nullptr)
			return;

		reshade::api::device *device = cmd->get_device();
		if (device == nullptr)
			return;

		CommandTargets targets;
		targets.render_targets.reserve(count);
		targets.render_target_views.reserve(count);
		std::lock_guard<std::mutex> lock(mutex_);
		for (uint32_t i = 0; i < count; ++i)
		{
			const reshade::api::resource_view view = rtvs != nullptr ? rtvs[i] : reshade::api::resource_view{};
			targets.render_target_views.push_back(view.handle);
			targets.render_targets.push_back(ResolveView(device, view, false));
		}
		targets.depth_stencil_view = dsv.handle;
		targets.depth_stencil = ResolveView(device, dsv, true);
		const uint64_t command_key = reinterpret_cast<uint64_t>(cmd);
		command_targets_[command_key] = std::move(targets);
		command_owners_[command_key] = device;
	}

	void ResourceTracker::RecordDraw(reshade::api::command_list *cmd)
	{
		if (cmd == nullptr)
			return;
		reshade::api::device *device = cmd->get_device();
		if (device == nullptr)
			return;

		std::lock_guard<std::mutex> lock(mutex_);
		const uint64_t command_key = reinterpret_cast<uint64_t>(cmd);
		const auto targets = command_targets_.find(command_key);
		if (targets == command_targets_.end())
			return;
		const auto states = command_resource_states_.find(command_key);

		auto record = [&](uint64_t handle, bool depth_stencil)
		{
			if (handle == 0)
				return;
			if (states != command_resource_states_.end())
			{
				const auto state = states->second.find(handle);
				if (state != states->second.end())
				{
					const auto usage = static_cast<reshade::api::resource_usage>(state->second);
					const bool valid_target_state = depth_stencil
						? HasUsage(usage, reshade::api::resource_usage::depth_stencil)
						: HasUsage(usage, reshade::api::resource_usage::render_target);
					if (!valid_target_state)
						return;
				}
			}
			auto resource = resources_.find(ResourceKey{ device, handle });
			if (resource == resources_.end())
				return;
			ResourceInfo &info = resource->second;
			++info.draw_calls;
			++pending_frame_draws_[device][handle];
			if (info.seen_in_draw)
				return;
			info.seen_in_draw = true;
			char message[256] = {};
			snprintf(message, sizeof(message),
				"Frame Warp: capture tracker saw a draw using %s 0x%llX (%ux%u, resource format %u, view format %u, samples %u)",
				info.is_depth_stencil ? "depth target" : "colour target",
				static_cast<unsigned long long>(info.handle), info.width, info.height, info.format,
				info.is_depth_stencil ? info.depth_stencil_view_format : info.render_target_view_format, info.samples);
			reshade::log::message(reshade::log::level::info, message);
		};

		for (size_t i = 0; i < targets->second.render_targets.size(); ++i)
		{
			const uint64_t handle = targets->second.render_targets[i];
			bool duplicate = false;
			for (size_t j = 0; j < i; ++j)
				if (targets->second.render_targets[j] == handle) { duplicate = true; break; }
			if (!duplicate)
				record(handle, false);
		}
		record(targets->second.depth_stencil, true);
	}



	void ResourceTracker::RecordBarrier(reshade::api::command_list *cmd, uint32_t count,
	                                    const reshade::api::resource *resources,
	                                    const reshade::api::resource_usage *old_states,
	                                    const reshade::api::resource_usage *new_states)
	{
		if (cmd == nullptr || count == 0 || resources == nullptr || old_states == nullptr || new_states == nullptr)
			return;

		reshade::api::device *device = cmd->get_device();
		if (device == nullptr)
			return;

		std::lock_guard<std::mutex> lock(mutex_);
		const uint64_t command_key = reinterpret_cast<uint64_t>(cmd);
		command_owners_[command_key] = device;
		auto &command_states = command_resource_states_[command_key];
		for (uint32_t i = 0; i < count; ++i)
		{
			const uint64_t handle = resources[i].handle;
			if (handle == 0)
				continue;

			command_states[handle] = static_cast<uint32_t>(new_states[i]);

			// A colour/depth target that becomes shader-readable is likely feeding
			// a later pass. This is a useful D3D12/Vulkan signal, not proof that it
			// is the final HUD-less scene input.
			const bool was_output =
				HasUsage(old_states[i], reshade::api::resource_usage::render_target) ||
				HasUsage(old_states[i], reshade::api::resource_usage::depth_stencil_write);
			const bool becomes_shader_read =
				HasUsage(new_states[i], reshade::api::resource_usage::shader_resource);
			if (!was_output || !becomes_shader_read)
				continue;

			const auto resource = resources_.find(ResourceKey{ device, handle });
			if (resource == resources_.end() || !resource->second.is_texture)
				continue;

			resource->second.seen_shader_read_after_write = true;
			++resource->second.shader_read_after_write_count;
			pending_frame_shader_reads_[device].insert(handle);
		}
	}

	void ResourceTracker::Present(reshade::api::swapchain *swapchain)
	{
		if (swapchain == nullptr)
			return;

		reshade::api::device *device = swapchain->get_device();
		if (device == nullptr)
			return;

		// Snapshot this present's draw counts. Draw callbacks for the next frame
		// may run concurrently and must not be cleared while this snapshot is processed.
		std::unordered_map<uint64_t, uint64_t> frame_draws;
		std::unordered_set<uint64_t> frame_shader_reads;
		uint64_t frame = 0;
		{
			std::lock_guard<std::mutex> lock(mutex_);
			frame = ++frame_counters_[device];
			const auto pending = pending_frame_draws_.find(device);
			if (pending != pending_frame_draws_.end())
				frame_draws.swap(pending->second);
			const auto pending_reads = pending_frame_shader_reads_.find(device);
			if (pending_reads != pending_frame_shader_reads_.end())
				frame_shader_reads.swap(pending_reads->second);
		}
		if (frame_draws.empty())
			return;

		const reshade::api::resource back_buffer = swapchain->get_current_back_buffer();
		if (back_buffer.handle == 0)
			return;
		const reshade::api::resource_desc output_desc = device->get_resource_desc(back_buffer);
		if (output_desc.type == reshade::api::resource_type::buffer ||
			output_desc.texture.width == 0 || output_desc.texture.height == 0)
			return;

		const uint32_t output_width = output_desc.texture.width;
		const uint32_t output_height = output_desc.texture.height;

		std::lock_guard<std::mutex> lock(mutex_);
		for (const auto &entry : frame_draws)
		{
			const auto resource = resources_.find(ResourceKey{ device, entry.first });
			if (resource == resources_.end())
				continue;

			ResourceInfo &info = resource->second;
			info.last_frame_draw_calls = entry.second;

			// A D3D12 resource transition from render/depth output to shader read
			// confirms that a later rendering pass consumes this target.
			if (frame_shader_reads.find(entry.first) == frame_shader_reads.end())
			{
				info.consecutive_present_count = 0;
				continue;
			}

			// The active back buffer is a presentation target, not the pre-UI scene
			// input sought by generic capture.
			if (entry.first == back_buffer.handle || !info.is_texture ||
				(!info.seen_as_render_target && !info.seen_as_depth_stencil) ||
				info.samples > 1 || info.width == 0 || info.height == 0)
				continue;

			// Accept dynamic-resolution targets from half to twice the output size.
			// Aspect ratio keeps unrelated shadow maps and UI surfaces out.
			if (static_cast<uint64_t>(info.width) * 2 < output_width ||
				static_cast<uint64_t>(info.height) * 2 < output_height ||
				static_cast<uint64_t>(info.width) > static_cast<uint64_t>(output_width) * 2 ||
				static_cast<uint64_t>(info.height) > static_cast<uint64_t>(output_height) * 2)
				continue;

			const uint64_t aspect_a = static_cast<uint64_t>(info.width) * output_height;
			const uint64_t aspect_b = static_cast<uint64_t>(info.height) * output_width;
			const uint64_t aspect_high = aspect_a > aspect_b ? aspect_a : aspect_b;
			const uint64_t aspect_low = aspect_a < aspect_b ? aspect_a : aspect_b;
			if (aspect_high == 0 || (aspect_high - aspect_low) * 100 > aspect_high * 5)
				continue;

			if (info.last_present_frame + 1 == frame)
				++info.consecutive_present_count;
			else
				info.consecutive_present_count = 1;
			info.last_present_frame = frame;

			if (info.consecutive_present_count < 4)
				continue;

			if (info.seen_as_render_target && !info.reported_render_target_candidate)
			{
				info.reported_render_target_candidate = true;
				char message[320] = {};
				snprintf(message, sizeof(message),
					"Frame Warp: persistent colour-target candidate 0x%llX (%ux%u, resource format %u, view format %u, samples %u, %llu draws/present); scene use is not yet verified",
					static_cast<unsigned long long>(info.handle), info.width, info.height, info.format,
					info.render_target_view_format, info.samples,
					static_cast<unsigned long long>(info.last_frame_draw_calls));
				reshade::log::message(reshade::log::level::info, message);
			}
			if (info.seen_as_depth_stencil && !info.reported_depth_stencil_candidate)
			{
				info.reported_depth_stencil_candidate = true;
				char message[320] = {};
				snprintf(message, sizeof(message),
					"Frame Warp: persistent depth-target candidate 0x%llX (%ux%u, resource format %u, view format %u, samples %u, %llu draws/present); scene depth is not yet verified",
					static_cast<unsigned long long>(info.handle), info.width, info.height, info.format,
					info.depth_stencil_view_format, info.samples,
					static_cast<unsigned long long>(info.last_frame_draw_calls));
				reshade::log::message(reshade::log::level::info, message);
			}
		}
	}

	void ResourceTracker::ResetCommandList(reshade::api::command_list *cmd)
	{
		if (cmd == nullptr)
			return;
		std::lock_guard<std::mutex> lock(mutex_);
		const uint64_t command_key = reinterpret_cast<uint64_t>(cmd);
		command_targets_.erase(command_key);
		command_resource_states_.erase(command_key);
		command_owners_.erase(command_key);
	}

	void ResourceTracker::DestroyDevice(reshade::api::device *device)
	{
		std::lock_guard<std::mutex> lock(mutex_);
		for (auto it = resources_.begin(); it != resources_.end();)
		{
			if (it->first.device == device)
				it = resources_.erase(it);
			else
				++it;
		}
		for (auto it = views_.begin(); it != views_.end();)
			if (it->first.device == device) it = views_.erase(it); else ++it;
		pending_frame_draws_.erase(device);
		frame_counters_.erase(device);
		pending_frame_shader_reads_.erase(device);
		for (auto it = command_owners_.begin(); it != command_owners_.end();)
		{
			if (it->second == device)
			{
				command_targets_.erase(it->first);
				command_resource_states_.erase(it->first);
				it = command_owners_.erase(it);
			}
			else
				++it;
		}
	}

	void OnInitResource(reshade::api::device *device, const reshade::api::resource_desc &desc,
	                    const reshade::api::subresource_data *, reshade::api::resource_usage,
	                    reshade::api::resource resource)
	{
		GetResourceTracker().Register(device, resource, desc);
	}

	void OnDestroyResource(reshade::api::device *device, reshade::api::resource resource)
	{
		GetResourceTracker().Unregister(device, resource);
	}

	void OnInitResourceView(reshade::api::device *device, reshade::api::resource resource,
	                        reshade::api::resource_usage usage_type,
	                        const reshade::api::resource_view_desc &desc,
	                        reshade::api::resource_view view)
	{
		GetResourceTracker().RegisterView(device, resource, usage_type, desc, view);
	}

	void OnDestroyResourceView(reshade::api::device *device, reshade::api::resource_view view)
	{
		GetResourceTracker().UnregisterView(device, view);
	}

	void OnBindRenderTargets(reshade::api::command_list *cmd, uint32_t count,
	                         const reshade::api::resource_view *rtvs, reshade::api::resource_view dsv)
	{
		GetResourceTracker().BindTargets(cmd, count, rtvs, dsv);
	}

	bool OnDraw(reshade::api::command_list *cmd, uint32_t, uint32_t, uint32_t, uint32_t)
	{
		GetResourceTracker().RecordDraw(cmd);
		return false;
	}

	bool OnDrawIndexed(reshade::api::command_list *cmd, uint32_t, uint32_t, uint32_t, int32_t, uint32_t)
	{
		GetResourceTracker().RecordDraw(cmd);
		return false;
	}

	bool OnDrawIndirect(reshade::api::command_list *cmd, reshade::api::indirect_command, reshade::api::resource, uint64_t, uint32_t, uint32_t)
	{
		GetResourceTracker().RecordDraw(cmd);
		return false;
	}

	void OnBarrier(reshade::api::command_list *cmd, uint32_t count,
	               const reshade::api::resource *resources,
	               const reshade::api::resource_usage *old_states,
	               const reshade::api::resource_usage *new_states)
	{
		GetResourceTracker().RecordBarrier(cmd, count, resources, old_states, new_states);
	}

	void OnPresent(reshade::api::swapchain *swapchain)
	{
		GetResourceTracker().Present(swapchain);
	}

	void OnResetCommandList(reshade::api::command_list *cmd)
	{
		GetResourceTracker().ResetCommandList(cmd);
	}

	void OnDestroyDevice(reshade::api::device *device)
	{
		GetResourceTracker().DestroyDevice(device);
	}
}
