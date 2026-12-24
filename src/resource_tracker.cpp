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
		// A draw invalidates the last known post-barrier state until a later
		// explicit legacy barrier establishes the resource's new state.
		constexpr uint32_t kUnknownResourceUsage = 0xFFFFFFFFu;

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
		info.resource_type = static_cast<uint32_t>(desc.type);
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
		auto pending_links = pending_frame_target_constant_buffers_.find(device);
		if (pending_links != pending_frame_target_constant_buffers_.end())
		{
			pending_links->second.erase(resource.handle);
			for (auto &target : pending_links->second)
				target.second.erase(resource.handle);
		}
		for (auto &command : command_constant_buffers_)
		{
			const auto owner = command_owners_.find(command.first);
			if (owner == command_owners_.end() || owner->second != device)
				continue;
			command.second.erase(std::remove_if(command.second.begin(), command.second.end(),
				[&](const CommandConstantBufferBinding &binding) { return binding.resource_handle == resource.handle; }),
				command.second.end());
		}
		for (auto &command : command_shader_resources_)
		{
			const auto owner = command_owners_.find(command.first);
			if (owner == command_owners_.end() || owner->second != device)
				continue;
			command.second.erase(std::remove_if(command.second.begin(), command.second.end(),
				[&](const CommandShaderResourceBinding &binding) { return binding.resource_handle == resource.handle; }),
				command.second.end());
		}
		for (auto &command : command_rendered_targets_)
		{
			const auto owner = command_owners_.find(command.first);
			if (owner != command_owners_.end() && owner->second == device)
				command.second.erase(resource.handle);
		}
		for (auto &table : descriptor_table_constant_buffers_)
		{
			if (table.first.device != device)
				continue;
			for (auto it = table.second.begin(); it != table.second.end();)
				if (it->second == resource.handle) it = table.second.erase(it); else ++it;
		}
		for (auto &table : descriptor_table_shader_resources_)
		{
			if (table.first.device != device)
				continue;
			for (auto it = table.second.begin(); it != table.second.end();)
				if (it->second.resource_handle == resource.handle) it = table.second.erase(it); else ++it;
		}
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
		for (auto &entry : queue_resource_states_)
		{
			const auto owner = queue_owners_.find(entry.first);
			if (owner != queue_owners_.end() && owner->second == device)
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
		for (auto &command : command_shader_resources_)
		{
			const auto owner = command_owners_.find(command.first);
			if (owner != command_owners_.end() && owner->second == device)
				command.second.erase(std::remove_if(command.second.begin(), command.second.end(),
					[&](const CommandShaderResourceBinding &binding)
					{
						return binding.view_handle == view.handle;
					}), command.second.end());
		}
		for (auto &table : descriptor_table_shader_resources_)
		{
			if (table.first.device != device)
				continue;
			for (auto it = table.second.begin(); it != table.second.end();)
				if (it->second.view_handle == view.handle) it = table.second.erase(it); else ++it;
		}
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

		// D3D11 automatically unbinds an SRV when the same resource becomes an
		// output. Mirror that here so stale bindings cannot look like later reads.
		auto bound_shader_resources = command_shader_resources_.find(command_key);
		if (bound_shader_resources != command_shader_resources_.end())
		{
			auto is_new_output = [&](uint64_t resource_handle)
			{
				if (resource_handle == 0)
					return false;
				if (targets.depth_stencil == resource_handle)
					return true;
				return std::find(targets.render_targets.begin(), targets.render_targets.end(),
				                 resource_handle) != targets.render_targets.end();
			};
			bound_shader_resources->second.erase(std::remove_if(
				bound_shader_resources->second.begin(), bound_shader_resources->second.end(),
				[&](const CommandShaderResourceBinding &binding)
				{
					return is_new_output(binding.resource_handle);
				}), bound_shader_resources->second.end());
		}

		command_targets_[command_key] = std::move(targets);
		command_owners_[command_key] = device;
	}


	void ResourceTracker::BindConstantBuffers(reshade::api::command_list *cmd, reshade::api::shader_stage stages,
	                                          reshade::api::pipeline_layout layout, uint32_t layout_param,
	                                          const reshade::api::descriptor_table_update &update)
	{
		if (cmd == nullptr || update.descriptors == nullptr || update.count == 0)
			return;
		if ((static_cast<uint32_t>(stages) & static_cast<uint32_t>(reshade::api::shader_stage::all_graphics)) == 0)
			return;
		if (update.type != reshade::api::descriptor_type::constant_buffer &&
			update.type != reshade::api::descriptor_type::constant_buffer_with_dynamic_offset)
			return;

		reshade::api::device *device = cmd->get_device();
		if (device == nullptr)
			return;

		const auto *ranges = static_cast<const reshade::api::buffer_range *>(update.descriptors);
		const uint32_t count = update.count > 256 ? 256 : update.count;
		const uint64_t command_key = reinterpret_cast<uint64_t>(cmd);

		std::lock_guard<std::mutex> lock(mutex_);
		command_owners_[command_key] = device;
		auto &bindings = command_constant_buffers_[command_key];
		for (uint32_t i = 0; i < count; ++i)
		{
			const uint32_t array_index = update.array_offset + i;
			auto existing = std::find_if(bindings.begin(), bindings.end(),
				[&](const CommandConstantBufferBinding &binding)
				{
					return binding.stages == static_cast<uint32_t>(stages) &&
						binding.layout == layout.handle &&
						binding.layout_param == layout_param &&
						binding.binding == update.binding &&
						binding.array_offset == array_index;
				});

			CommandConstantBufferBinding binding = {};
			binding.stages = static_cast<uint32_t>(stages);
			binding.layout = layout.handle;
			binding.layout_param = layout_param;
			binding.binding = update.binding;
			binding.array_offset = array_index;
			binding.resource_handle = ranges[i].buffer.handle;

			if (existing != bindings.end())
				*existing = binding;
			else if (bindings.size() < 1024)
				bindings.push_back(binding);
		}
	}



	void ResourceTracker::BindShaderResources(reshade::api::command_list *cmd, reshade::api::shader_stage stages,
	                                          reshade::api::pipeline_layout layout, uint32_t layout_param,
	                                          const reshade::api::descriptor_table_update &update)
	{
		if (cmd == nullptr || update.descriptors == nullptr || update.count == 0)
			return;
		if ((static_cast<uint32_t>(stages) & static_cast<uint32_t>(reshade::api::shader_stage::all_graphics)) == 0)
			return;
		const bool is_view_array =
			update.type == reshade::api::descriptor_type::shader_resource_view ||
			update.type == reshade::api::descriptor_type::buffer_shader_resource_view;
		const bool is_sampler_view_array = update.type == reshade::api::descriptor_type::sampler_with_resource_view;
		if (!is_view_array && !is_sampler_view_array)
			return;

		reshade::api::device *device = cmd->get_device();
		if (device == nullptr)
			return;
		const auto *views = is_view_array
			? static_cast<const reshade::api::resource_view *>(update.descriptors) : nullptr;
		const auto *sampler_views = is_sampler_view_array
			? static_cast<const reshade::api::sampler_with_resource_view *>(update.descriptors) : nullptr;
		const uint32_t count = update.count > 256 ? 256 : update.count;
		const uint64_t command_key = reinterpret_cast<uint64_t>(cmd);

		std::lock_guard<std::mutex> lock(mutex_);
		command_owners_[command_key] = device;
		auto &bindings = command_shader_resources_[command_key];
		for (uint32_t i = 0; i < count; ++i)
		{
			const reshade::api::resource_view view = is_view_array ? views[i] : sampler_views[i].view;
			const uint32_t array_index = update.array_offset + i;
			auto existing = std::find_if(bindings.begin(), bindings.end(),
				[&](const CommandShaderResourceBinding &binding)
				{
					return binding.stages == static_cast<uint32_t>(stages) &&
						binding.layout == layout.handle &&
						binding.layout_param == layout_param &&
						binding.binding == update.binding &&
						binding.array_offset == array_index;
				});

			uint64_t resource_handle = 0;
			if (view.handle != 0)
			{
				const auto tracked = views_.find(ResourceKey{ device, view.handle });
				resource_handle = tracked != views_.end()
					? tracked->second.resource_handle : device->get_resource_from_view(view).handle;
			}

			CommandShaderResourceBinding binding = {};
			binding.stages = static_cast<uint32_t>(stages);
			binding.layout = layout.handle;
			binding.layout_param = layout_param;
			binding.binding = update.binding;
			binding.array_offset = array_index;
			binding.resource_handle = resource_handle;
			binding.view_handle = view.handle;

			if (existing != bindings.end())
				*existing = binding;
			else if (bindings.size() < 2048)
				bindings.push_back(binding);
		}
	}

	void ResourceTracker::UpdateConstantBufferDescriptors(reshade::api::device *device, uint32_t count,
	                                                      const reshade::api::descriptor_table_update *updates)
	{
		if (device == nullptr || count == 0 || updates == nullptr)
			return;
		std::lock_guard<std::mutex> lock(mutex_);
		for (uint32_t i = 0; i < count; ++i)
		{
			const reshade::api::descriptor_table_update &update = updates[i];
			if (update.table.handle == 0 || update.count == 0)
				continue;
			auto &slots = descriptor_table_constant_buffers_[ResourceKey{ device, update.table.handle }];
			const bool is_constant_buffer =
				update.type == reshade::api::descriptor_type::constant_buffer ||
				update.type == reshade::api::descriptor_type::constant_buffer_with_dynamic_offset;
			const auto *ranges = is_constant_buffer
				? static_cast<const reshade::api::buffer_range *>(update.descriptors) : nullptr;
			const uint32_t descriptor_count = update.count > 256 ? 256 : update.count;
			for (uint32_t n = 0; n < descriptor_count; ++n)
			{
				const uint64_t slot = (static_cast<uint64_t>(update.binding) << 32) |
					static_cast<uint64_t>(update.array_offset + n);
				if (ranges != nullptr)
					slots[slot] = ranges[n].buffer.handle;
				else
					slots.erase(slot);
			}
			if (slots.empty())
				descriptor_table_constant_buffers_.erase(ResourceKey{ device, update.table.handle });
		}
	}

	void ResourceTracker::CopyConstantBufferDescriptors(reshade::api::device *device, uint32_t count,
	                                                    const reshade::api::descriptor_table_copy *copies)
	{
		if (device == nullptr || count == 0 || copies == nullptr)
			return;
		std::lock_guard<std::mutex> lock(mutex_);
		for (uint32_t i = 0; i < count; ++i)
		{
			const reshade::api::descriptor_table_copy &copy = copies[i];
			if (copy.dest_table.handle == 0 || copy.count == 0)
				continue;

			const uint32_t descriptor_count = copy.count > 256 ? 256 : copy.count;
			std::vector<uint64_t> source_values(descriptor_count, 0);
			const auto source = descriptor_table_constant_buffers_.find(ResourceKey{ device, copy.source_table.handle });
			for (uint32_t n = 0; n < descriptor_count; ++n)
			{
				const uint64_t source_slot = (static_cast<uint64_t>(copy.source_binding) << 32) |
					static_cast<uint64_t>(copy.source_array_offset + n);
				if (source != descriptor_table_constant_buffers_.end())
				{
					const auto value = source->second.find(source_slot);
					if (value != source->second.end())
						source_values[n] = value->second;
				}
			}

			auto &destination = descriptor_table_constant_buffers_[ResourceKey{ device, copy.dest_table.handle }];
			for (uint32_t n = 0; n < descriptor_count; ++n)
			{
				const uint64_t destination_slot = (static_cast<uint64_t>(copy.dest_binding) << 32) |
					static_cast<uint64_t>(copy.dest_array_offset + n);
				if (source_values[n] != 0)
					destination[destination_slot] = source_values[n];
				else
					destination.erase(destination_slot);
			}
			if (destination.empty())
				descriptor_table_constant_buffers_.erase(ResourceKey{ device, copy.dest_table.handle });
		}
	}


	void ResourceTracker::UpdateShaderResourceDescriptors(reshade::api::device *device, uint32_t count,
	                                                      const reshade::api::descriptor_table_update *updates)
	{
		if (device == nullptr || count == 0 || updates == nullptr)
			return;
		std::lock_guard<std::mutex> lock(mutex_);
		for (uint32_t i = 0; i < count; ++i)
		{
			const reshade::api::descriptor_table_update &update = updates[i];
			if (update.table.handle == 0 || update.count == 0)
				continue;

			const bool is_view_array =
				update.type == reshade::api::descriptor_type::shader_resource_view ||
				update.type == reshade::api::descriptor_type::buffer_shader_resource_view;
			const bool is_sampler_view_array =
				update.type == reshade::api::descriptor_type::sampler_with_resource_view;
			const auto *views = is_view_array
				? static_cast<const reshade::api::resource_view *>(update.descriptors) : nullptr;
			const auto *sampler_views = is_sampler_view_array
				? static_cast<const reshade::api::sampler_with_resource_view *>(update.descriptors) : nullptr;
			auto &slots = descriptor_table_shader_resources_[ResourceKey{ device, update.table.handle }];
			const uint32_t descriptor_count = update.count > 256 ? 256 : update.count;
			for (uint32_t n = 0; n < descriptor_count; ++n)
			{
				const uint64_t slot = (static_cast<uint64_t>(update.binding) << 32) |
					static_cast<uint64_t>(update.array_offset + n);
				if (views == nullptr && sampler_views == nullptr)
				{
					slots.erase(slot);
					continue;
				}
				const reshade::api::resource_view view = views != nullptr ? views[n] : sampler_views[n].view;
				if (view.handle == 0)
				{
					slots.erase(slot);
					continue;
				}
				const auto tracked = views_.find(ResourceKey{ device, view.handle });
				const uint64_t resource_handle = tracked != views_.end()
					? tracked->second.resource_handle : device->get_resource_from_view(view).handle;
				if (resource_handle == 0)
				{
					slots.erase(slot);
					continue;
				}
				slots[slot] = TableShaderResourceEntry{ resource_handle, view.handle };
			}
			if (slots.empty())
				descriptor_table_shader_resources_.erase(ResourceKey{ device, update.table.handle });
		}
	}

	void ResourceTracker::CopyShaderResourceDescriptors(reshade::api::device *device, uint32_t count,
	                                                    const reshade::api::descriptor_table_copy *copies)
	{
		if (device == nullptr || count == 0 || copies == nullptr)
			return;
		std::lock_guard<std::mutex> lock(mutex_);
		for (uint32_t i = 0; i < count; ++i)
		{
			const reshade::api::descriptor_table_copy &copy = copies[i];
			if (copy.dest_table.handle == 0 || copy.count == 0)
				continue;

			const uint32_t descriptor_count = copy.count > 256 ? 256 : copy.count;
			std::vector<TableShaderResourceEntry> source_values(descriptor_count);
			const auto source = descriptor_table_shader_resources_.find(ResourceKey{ device, copy.source_table.handle });
			for (uint32_t n = 0; n < descriptor_count; ++n)
			{
				const uint64_t source_slot = (static_cast<uint64_t>(copy.source_binding) << 32) |
					static_cast<uint64_t>(copy.source_array_offset + n);
				if (source != descriptor_table_shader_resources_.end())
				{
					const auto value = source->second.find(source_slot);
					if (value != source->second.end())
						source_values[n] = value->second;
				}
			}

			auto &destination = descriptor_table_shader_resources_[ResourceKey{ device, copy.dest_table.handle }];
			for (uint32_t n = 0; n < descriptor_count; ++n)
			{
				const uint64_t destination_slot = (static_cast<uint64_t>(copy.dest_binding) << 32) |
					static_cast<uint64_t>(copy.dest_array_offset + n);
				if (source_values[n].resource_handle != 0)
					destination[destination_slot] = source_values[n];
				else
					destination.erase(destination_slot);
			}
			if (destination.empty())
				descriptor_table_shader_resources_.erase(ResourceKey{ device, copy.dest_table.handle });
		}
	}

	void ResourceTracker::BindDescriptorTables(reshade::api::command_list *cmd, reshade::api::shader_stage stages,
	                                           reshade::api::pipeline_layout layout, uint32_t first, uint32_t count,
	                                           const reshade::api::descriptor_table *tables,
	                                           uint32_t, const uint32_t *)
	{
		if (cmd == nullptr || tables == nullptr || count == 0 ||
			(static_cast<uint32_t>(stages) & static_cast<uint32_t>(reshade::api::shader_stage::all_graphics)) == 0)
			return;
		reshade::api::device *device = cmd->get_device();
		if (device == nullptr)
			return;
		const uint64_t command_key = reinterpret_cast<uint64_t>(cmd);
		std::lock_guard<std::mutex> lock(mutex_);
		command_owners_[command_key] = device;
		auto &bindings = command_constant_buffers_[command_key];
		auto &shader_resources = command_shader_resources_[command_key];
		const uint32_t table_count = count > 64 ? 64 : count;
		for (uint32_t i = 0; i < table_count; ++i)
		{
			const uint32_t layout_param = first + i;
			bindings.erase(std::remove_if(bindings.begin(), bindings.end(),
				[&](const CommandConstantBufferBinding &binding)
				{
					return binding.stages == static_cast<uint32_t>(stages) &&
						binding.layout == layout.handle && binding.layout_param == layout_param;
				}), bindings.end());
			shader_resources.erase(std::remove_if(shader_resources.begin(), shader_resources.end(),
				[&](const CommandShaderResourceBinding &binding)
				{
					return binding.stages == static_cast<uint32_t>(stages) &&
						binding.layout == layout.handle && binding.layout_param == layout_param;
				}), shader_resources.end());

			if (tables[i].handle == 0)
				continue;
			const ResourceKey table_key{ device, tables[i].handle };
			const auto cb_table = descriptor_table_constant_buffers_.find(table_key);
			if (cb_table != descriptor_table_constant_buffers_.end())
			{
				for (const auto &slot : cb_table->second)
				{
					if (bindings.size() >= 1024)
						break;
					CommandConstantBufferBinding binding = {};
					binding.stages = static_cast<uint32_t>(stages);
					binding.layout = layout.handle;
					binding.layout_param = layout_param;
					binding.binding = static_cast<uint32_t>(slot.first >> 32);
					binding.array_offset = static_cast<uint32_t>(slot.first);
					binding.resource_handle = slot.second;
					bindings.push_back(binding);
				}
			}

			const auto srv_table = descriptor_table_shader_resources_.find(table_key);
			if (srv_table != descriptor_table_shader_resources_.end())
			{
				for (const auto &slot : srv_table->second)
				{
					if (shader_resources.size() >= 2048)
						break;
					CommandShaderResourceBinding binding = {};
					binding.stages = static_cast<uint32_t>(stages);
					binding.layout = layout.handle;
					binding.layout_param = layout_param;
					binding.binding = static_cast<uint32_t>(slot.first >> 32);
					binding.array_offset = static_cast<uint32_t>(slot.first);
					binding.resource_handle = slot.second.resource_handle;
					binding.view_handle = slot.second.view_handle;
					shader_resources.push_back(binding);
				}
			}
		}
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
		const auto bound_constant_buffers = command_constant_buffers_.find(command_key);
		const auto bound_shader_resources = command_shader_resources_.find(command_key);
		auto &rendered_targets = command_rendered_targets_[command_key];

		// A render target sampled by a later draw is evidence of a scene input.
		// This works for D3D11 too, where explicit resource barriers are unavailable.
		if (bound_shader_resources != command_shader_resources_.end())
		{
			for (const CommandShaderResourceBinding &binding : bound_shader_resources->second)
			{
				const uint64_t handle = binding.resource_handle;
				if (handle == 0 || rendered_targets.find(handle) == rendered_targets.end())
					continue;
				const auto sampled = resources_.find(ResourceKey{ device, handle });
				if (sampled != resources_.end() && sampled->second.is_texture &&
					(sampled->second.seen_as_render_target || sampled->second.seen_as_depth_stencil))
					pending_frame_shader_reads_[device].insert(handle);
			}
		}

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

		auto mark_rendered_target = [&](uint64_t handle, bool depth_stencil)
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
			const auto resource = resources_.find(ResourceKey{ device, handle });
			if (resource != resources_.end() && resource->second.is_texture)
				rendered_targets.insert(handle);
		};

		auto associate_constant_buffers = [&](uint64_t target_handle)
		{
			if (target_handle == 0 || bound_constant_buffers == command_constant_buffers_.end())
				return;
			auto &links = pending_frame_target_constant_buffers_[device][target_handle];
			for (const CommandConstantBufferBinding &binding : bound_constant_buffers->second)
			{
				const uint64_t buffer_handle = binding.resource_handle;
				if (buffer_handle == 0)
					continue;
				const auto buffer = resources_.find(ResourceKey{ device, buffer_handle });
				if (buffer == resources_.end() || buffer->second.is_texture ||
					!HasUsage(static_cast<reshade::api::resource_usage>(buffer->second.usage),
					          reshade::api::resource_usage::constant_buffer))
					continue;
				auto link = links.find(buffer_handle);
				if (link == links.end())
				{
					if (links.size() >= 128)
						continue;
					link = links.emplace(buffer_handle, 0).first;
				}
				++link->second;
			}
		};

		for (size_t i = 0; i < targets->second.render_targets.size(); ++i)
		{
			const uint64_t handle = targets->second.render_targets[i];
			bool duplicate = false;
			for (size_t j = 0; j < i; ++j)
				if (targets->second.render_targets[j] == handle) { duplicate = true; break; }
			if (!duplicate)
			{
				record(handle, false);
				mark_rendered_target(handle, false);
				associate_constant_buffers(handle);
			}
		}
		record(targets->second.depth_stencil, true);
		mark_rendered_target(targets->second.depth_stencil, true);
		associate_constant_buffers(targets->second.depth_stencil);

		// Do not carry a stale pre-draw state into Present. A later legacy
		// barrier in this command list will replace the sentinel with a known
		// state; an unobserved enhanced barrier therefore remains safely unknown.
		auto &final_states = command_resource_states_[command_key];
		for (uint64_t handle : targets->second.render_targets)
			if (handle != 0) final_states[handle] = kUnknownResourceUsage;
		if (targets->second.depth_stencil != 0)
			final_states[targets->second.depth_stencil] = kUnknownResourceUsage;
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


	void ResourceTracker::ExecuteCommandList(reshade::api::command_queue *queue, reshade::api::command_list *cmd)
	{
		if (queue == nullptr || cmd == nullptr)
			return;
		reshade::api::device *device = queue->get_device();
		if (device == nullptr || cmd->get_device() != device)
			return;

		const uint64_t command_key = reinterpret_cast<uint64_t>(cmd);
		std::lock_guard<std::mutex> lock(mutex_);
		command_owners_[command_key] = device;
		queue_owners_[queue] = device;
		const auto states = command_resource_states_.find(command_key);
		if (states == command_resource_states_.end())
			return;

		auto &submitted_states = queue_resource_states_[queue];
		for (const auto &state : states->second)
			submitted_states[state.first] = state.second;
	}

	bool ResourceTracker::GetQueueResourceState(reshade::api::device *device, reshade::api::command_queue *queue,
	                                            uint64_t resource_handle, uint32_t &usage)
	{
		if (device == nullptr || queue == nullptr || resource_handle == 0 || queue->get_device() != device)
			return false;
		std::lock_guard<std::mutex> lock(mutex_);
		const auto owner = queue_owners_.find(queue);
		if (owner == queue_owners_.end() || owner->second != device)
			return false;
		const auto states = queue_resource_states_.find(queue);
		if (states == queue_resource_states_.end())
			return false;
		const auto state = states->second.find(resource_handle);
		if (state == states->second.end() || state->second == kUnknownResourceUsage)
			return false;
		usage = state->second;
		return true;
	}

	void ResourceTracker::ExecuteSecondaryCommandList(reshade::api::command_list *cmd,
	                                                   reshade::api::command_list *secondary)
	{
		if (cmd == nullptr || secondary == nullptr)
			return;
		reshade::api::device *device = cmd->get_device();
		if (device == nullptr || secondary->get_device() != device)
			return;

		const uint64_t command_key = reinterpret_cast<uint64_t>(cmd);
		const uint64_t secondary_key = reinterpret_cast<uint64_t>(secondary);
		std::lock_guard<std::mutex> lock(mutex_);
		command_owners_[command_key] = device;
		const auto secondary_states = command_resource_states_.find(secondary_key);
		if (secondary_states == command_resource_states_.end())
			return;
		auto &primary_states = command_resource_states_[command_key];
		for (const auto &state : secondary_states->second)
			primary_states[state.first] = state.second;
	}

	void ResourceTracker::Present(reshade::api::command_queue *queue, reshade::api::swapchain *swapchain)
	{
		if (swapchain == nullptr)
			return;

		reshade::api::device *device = swapchain->get_device();
		if (device == nullptr || (queue != nullptr && queue->get_device() != device))
			return;

		// Snapshot this present's draw counts. Draw callbacks for the next frame
		// may run concurrently and must not be cleared while this snapshot is processed.
		std::unordered_map<uint64_t, uint64_t> frame_draws;
		std::unordered_set<uint64_t> frame_shader_reads;
		std::unordered_map<uint64_t, std::unordered_map<uint64_t, uint64_t>> frame_target_constant_buffers;
		std::unordered_map<uint64_t, uint32_t> submitted_resource_states;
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
			const auto pending_links = pending_frame_target_constant_buffers_.find(device);
			if (pending_links != pending_frame_target_constant_buffers_.end())
				frame_target_constant_buffers.swap(pending_links->second);
			const auto queue_states = queue_resource_states_.find(queue);
			if (queue_states != queue_resource_states_.end())
			{
				// Only copy state entries for resources touched this frame, rather
				// than cloning the entire queue history on every present.
				for (const auto &draw : frame_draws)
				{
					const auto state = queue_states->second.find(draw.first);
					if (state != queue_states->second.end())
						submitted_resource_states.emplace(state->first, state->second);
				}
			}
			for (const auto &owner : command_owners_)
				if (owner.second == device)
					command_rendered_targets_[owner.first].clear();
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

		std::vector<TargetBufferObservation> observations;
		std::unique_lock<std::mutex> lock(mutex_);
		for (const auto &entry : frame_draws)
		{
			const auto resource = resources_.find(ResourceKey{ device, entry.first });
			if (resource == resources_.end())
				continue;

			ResourceInfo &info = resource->second;
			info.last_frame_draw_calls = entry.second;

			// Either an explicit API barrier or a later graphics draw sampled this
			// previously rendered target. This also covers D3D11, which has no barriers.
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

			auto queue_buffer_observation = [&](bool depth_stencil)
			{
				const auto linked = frame_target_constant_buffers.find(info.handle);
				if (linked == frame_target_constant_buffers.end() || linked->second.empty())
					return;
				std::vector<std::pair<uint64_t, uint64_t>> ranked(linked->second.begin(), linked->second.end());
				std::sort(ranked.begin(), ranked.end(),
					[](const auto &a, const auto &b) { return a.second > b.second; });
				if (ranked.size() > 6)
					ranked.resize(6);
				TargetBufferObservation observation;
				observation.target_handle = info.handle;
				observation.depth_stencil = depth_stencil;
				observation.resource_type = info.resource_type;
				observation.width = info.width;
				observation.height = info.height;
				observation.depth_or_layers = info.depth_or_layers;
				observation.mip_levels = info.mip_levels;
				observation.samples = info.samples;
				observation.resource_format = info.format;
				observation.view_format = depth_stencil
					? info.depth_stencil_view_format : info.render_target_view_format;
				observation.usage = info.usage;
				observation.draw_calls = info.last_frame_draw_calls;
				const auto submitted = submitted_resource_states.find(info.handle);
				if (submitted != submitted_resource_states.end())
				{
					observation.queue_state = submitted->second;
					observation.queue_state_known = submitted->second != kUnknownResourceUsage;
				}
				observation.buffers = std::move(ranked);
				observations.push_back(std::move(observation));
			};
			if (info.seen_as_render_target)
				queue_buffer_observation(false);
			if (info.seen_as_depth_stencil)
				queue_buffer_observation(true);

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
				const auto linked = frame_target_constant_buffers.find(info.handle);
				if (linked != frame_target_constant_buffers.end() && !linked->second.empty())
				{
					std::vector<std::pair<uint64_t, uint64_t>> ranked_buffers(linked->second.begin(), linked->second.end());
					std::sort(ranked_buffers.begin(), ranked_buffers.end(),
						[](const auto &a, const auto &b) { return a.second > b.second; });
					char buffers_message[384] = {};
					size_t used = static_cast<size_t>(snprintf(buffers_message, sizeof(buffers_message),
						"Frame Warp: constant buffers used by colour target 0x%llX:",
						static_cast<unsigned long long>(info.handle)));
					for (size_t n = 0; n < ranked_buffers.size() && n < 6 && used < sizeof(buffers_message); ++n)
					{
						const int written = snprintf(buffers_message + used, sizeof(buffers_message) - used,
							" 0x%llX(%llu)", static_cast<unsigned long long>(ranked_buffers[n].first),
							static_cast<unsigned long long>(ranked_buffers[n].second));
						if (written <= 0) break;
						used += static_cast<size_t>(written);
					}
					reshade::log::message(reshade::log::level::info, buffers_message);
				}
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
				const auto linked = frame_target_constant_buffers.find(info.handle);
				if (linked != frame_target_constant_buffers.end() && !linked->second.empty())
				{
					std::vector<std::pair<uint64_t, uint64_t>> ranked_buffers(linked->second.begin(), linked->second.end());
					std::sort(ranked_buffers.begin(), ranked_buffers.end(),
						[](const auto &a, const auto &b) { return a.second > b.second; });
					char buffers_message[384] = {};
					size_t used = static_cast<size_t>(snprintf(buffers_message, sizeof(buffers_message),
						"Frame Warp: constant buffers used by depth target 0x%llX:",
						static_cast<unsigned long long>(info.handle)));
					for (size_t n = 0; n < ranked_buffers.size() && n < 6 && used < sizeof(buffers_message); ++n)
					{
						const int written = snprintf(buffers_message + used, sizeof(buffers_message) - used,
							" 0x%llX(%llu)", static_cast<unsigned long long>(ranked_buffers[n].first),
							static_cast<unsigned long long>(ranked_buffers[n].second));
						if (written <= 0) break;
						used += static_cast<size_t>(written);
					}
					reshade::log::message(reshade::log::level::info, buffers_message);
				}
			}
		}
		lock.unlock();
		if (!observations.empty())
			OnSceneTargetBufferBindings(device, observations);
	}

	void ResourceTracker::ResetCommandList(reshade::api::command_list *cmd)
	{
		if (cmd == nullptr)
			return;
		std::lock_guard<std::mutex> lock(mutex_);
		const uint64_t command_key = reinterpret_cast<uint64_t>(cmd);
		command_targets_.erase(command_key);
		command_resource_states_.erase(command_key);
		command_constant_buffers_.erase(command_key);
		command_shader_resources_.erase(command_key);
		command_rendered_targets_.erase(command_key);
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
		for (auto it = descriptor_table_constant_buffers_.begin(); it != descriptor_table_constant_buffers_.end();)
			if (it->first.device == device) it = descriptor_table_constant_buffers_.erase(it); else ++it;
		for (auto it = descriptor_table_shader_resources_.begin(); it != descriptor_table_shader_resources_.end();)
			if (it->first.device == device) it = descriptor_table_shader_resources_.erase(it); else ++it;
		for (auto it = queue_owners_.begin(); it != queue_owners_.end();)
		{
			if (it->second == device)
			{
				queue_resource_states_.erase(it->first);
				it = queue_owners_.erase(it);
			}
			else
				++it;
		}
		pending_frame_draws_.erase(device);
		pending_frame_target_constant_buffers_.erase(device);
		frame_counters_.erase(device);
		pending_frame_shader_reads_.erase(device);
		for (auto it = command_owners_.begin(); it != command_owners_.end();)
		{
			if (it->second == device)
			{
				command_targets_.erase(it->first);
				command_resource_states_.erase(it->first);
				command_constant_buffers_.erase(it->first);
				command_shader_resources_.erase(it->first);
				command_rendered_targets_.erase(it->first);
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

	void OnPushDescriptors(reshade::api::command_list *cmd, reshade::api::shader_stage stages,
	                      reshade::api::pipeline_layout layout, uint32_t layout_param,
	                      const reshade::api::descriptor_table_update &update)
	{
		GetResourceTracker().BindConstantBuffers(cmd, stages, layout, layout_param, update);
		GetResourceTracker().BindShaderResources(cmd, stages, layout, layout_param, update);
	}

	bool OnUpdateDescriptorTables(reshade::api::device *device, uint32_t count,
	                              const reshade::api::descriptor_table_update *updates)
	{
		GetResourceTracker().UpdateConstantBufferDescriptors(device, count, updates);
		GetResourceTracker().UpdateShaderResourceDescriptors(device, count, updates);
		return false;
	}

	bool OnCopyDescriptorTables(reshade::api::device *device, uint32_t count,
	                            const reshade::api::descriptor_table_copy *copies)
	{
		GetResourceTracker().CopyConstantBufferDescriptors(device, count, copies);
		GetResourceTracker().CopyShaderResourceDescriptors(device, count, copies);
		return false;
	}

	void OnBindDescriptorTables(reshade::api::command_list *cmd, reshade::api::shader_stage stages,
	                            reshade::api::pipeline_layout layout, uint32_t first, uint32_t count,
	                            const reshade::api::descriptor_table *tables,
	                            uint32_t dynamic_offset_count, const uint32_t *dynamic_offsets)
	{
		GetResourceTracker().BindDescriptorTables(cmd, stages, layout, first, count, tables,
		                                          dynamic_offset_count, dynamic_offsets);
	}

	void OnBarrier(reshade::api::command_list *cmd, uint32_t count,
	               const reshade::api::resource *resources,
	               const reshade::api::resource_usage *old_states,
	               const reshade::api::resource_usage *new_states)
	{
		GetResourceTracker().RecordBarrier(cmd, count, resources, old_states, new_states);
	}

	void OnExecuteCommandList(reshade::api::command_queue *queue, reshade::api::command_list *cmd)
	{
		GetResourceTracker().ExecuteCommandList(queue, cmd);
	}

	void OnExecuteSecondaryCommandList(reshade::api::command_list *cmd, reshade::api::command_list *secondary)
	{
		GetResourceTracker().ExecuteSecondaryCommandList(cmd, secondary);
	}

	void OnPresent(reshade::api::command_queue *queue, reshade::api::swapchain *swapchain)
	{
		GetResourceTracker().Present(queue, swapchain);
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
