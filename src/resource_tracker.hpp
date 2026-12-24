// Resource tracking for generic NGX capture.
// Adapted from the resource-lifetime and view-tracking design in CyGPUInspector.
// Copyright (C) 2026 Cyberalien. Licensed under GNU AGPL v3 or later.
// Original project: https://github.com/MrMybal/CyGPUInspector
#pragma once

#include <reshade.hpp>
#include <cstdint>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ngx_capture
{
	struct ResourceInfo
	{
		uint64_t handle = 0;
		uint32_t resource_type = 0;
		uint32_t format = 0;
		uint32_t render_target_view_format = 0;
		uint32_t depth_stencil_view_format = 0;
		uint32_t width = 0;
		uint32_t height = 0;
		uint32_t depth_or_layers = 0;
		uint32_t mip_levels = 0;
		uint32_t samples = 0;
		uint32_t usage = 0;
		uint64_t buffer_size = 0;
		bool is_texture = false;
		bool is_render_target = false;
		bool is_depth_stencil = false;
		bool seen_as_render_target = false;
		bool seen_as_depth_stencil = false;
		bool seen_in_draw = false;
		uint64_t draw_calls = 0;
		uint64_t last_frame_draw_calls = 0;
		uint64_t last_present_frame = 0;
		uint32_t consecutive_present_count = 0;
		bool reported_render_target_candidate = false;
		bool reported_depth_stencil_candidate = false;
		bool seen_shader_read_after_write = false;
		uint64_t shader_read_after_write_count = 0;
	};

	struct CommandTargets
	{
		std::vector<uint64_t> render_targets;
		std::vector<uint64_t> render_target_views;
		uint64_t depth_stencil = 0;
		uint64_t depth_stencil_view = 0;
	};

	struct CommandConstantBufferBinding
	{
		uint32_t stages = 0;
		uint64_t layout = 0;
		uint32_t layout_param = 0;
		uint32_t binding = 0;
		uint32_t array_offset = 0;
		uint64_t resource_handle = 0;
	};

	struct TargetBufferObservation
	{
		uint64_t target_handle = 0;
		bool depth_stencil = false;
		uint32_t resource_type = 0;
		uint32_t width = 0;
		uint32_t height = 0;
		uint32_t depth_or_layers = 0;
		uint32_t mip_levels = 0;
		uint32_t samples = 0;
		uint32_t resource_format = 0;
		uint32_t view_format = 0;
		uint32_t usage = 0;
		uint64_t draw_calls = 0;
		bool queue_state_known = false;
		// ReShade usage/access value: enhanced barriers do not expose layout here.
		uint32_t queue_state = 0;
		std::vector<std::pair<uint64_t, uint64_t>> buffers;
	};

	struct CommandShaderResourceBinding
	{
		uint32_t stages = 0;
		uint64_t layout = 0;
		uint32_t layout_param = 0;
		uint32_t binding = 0;
		uint32_t array_offset = 0;
		uint64_t resource_handle = 0;
		uint64_t view_handle = 0;
	};

	struct TableShaderResourceEntry
	{
		uint64_t resource_handle = 0;
		uint64_t view_handle = 0;
	};

	class ResourceTracker
	{
		struct ResourceKey
		{
			reshade::api::device *device = nullptr;
			uint64_t handle = 0;
			bool operator==(const ResourceKey &other) const noexcept { return device == other.device && handle == other.handle; }
		};
		struct ResourceKeyHash
		{
			size_t operator()(const ResourceKey &key) const noexcept
			{
				const size_t a = std::hash<void *>{}(key.device);
				const size_t b = std::hash<uint64_t>{}(key.handle);
				return a ^ (b + 0x9e3779b9u + (a << 6) + (a >> 2));
			}
		};
		struct ResourceViewInfo
		{
			uint64_t resource_handle = 0;
			uint32_t usage = 0;
			uint32_t format = 0;
		};
	public:
		void Register(reshade::api::device *device, reshade::api::resource resource,
		              const reshade::api::resource_desc &desc);
		void Unregister(reshade::api::device *device, reshade::api::resource resource);
		void RegisterView(reshade::api::device *device, reshade::api::resource resource,
		                  reshade::api::resource_usage usage_type,
		                  const reshade::api::resource_view_desc &desc,
		                  reshade::api::resource_view view);
		void UnregisterView(reshade::api::device *device, reshade::api::resource_view view);
		void BindTargets(reshade::api::command_list *cmd, uint32_t count,
		                 const reshade::api::resource_view *rtvs, reshade::api::resource_view dsv);
		void RecordDraw(reshade::api::command_list *cmd);
		void BindConstantBuffers(reshade::api::command_list *cmd, reshade::api::shader_stage stages,
		                         reshade::api::pipeline_layout layout, uint32_t layout_param,
		                         const reshade::api::descriptor_table_update &update);
		void BindShaderResources(reshade::api::command_list *cmd, reshade::api::shader_stage stages,
		                         reshade::api::pipeline_layout layout, uint32_t layout_param,
		                         const reshade::api::descriptor_table_update &update);
		void UpdateConstantBufferDescriptors(reshade::api::device *device, uint32_t count,
		                                     const reshade::api::descriptor_table_update *updates);
		void CopyConstantBufferDescriptors(reshade::api::device *device, uint32_t count,
		                                   const reshade::api::descriptor_table_copy *copies);
		void UpdateShaderResourceDescriptors(reshade::api::device *device, uint32_t count,
		                                     const reshade::api::descriptor_table_update *updates);
		void CopyShaderResourceDescriptors(reshade::api::device *device, uint32_t count,
		                                   const reshade::api::descriptor_table_copy *copies);
		void BindDescriptorTables(reshade::api::command_list *cmd, reshade::api::shader_stage stages,
		                          reshade::api::pipeline_layout layout, uint32_t first, uint32_t count,
		                          const reshade::api::descriptor_table *tables,
		                          uint32_t dynamic_offset_count, const uint32_t *dynamic_offsets);
		void RecordBarrier(reshade::api::command_list *cmd, uint32_t count,
		                   const reshade::api::resource *resources,
		                   const reshade::api::resource_usage *old_states,
		                   const reshade::api::resource_usage *new_states);
		void ExecuteCommandList(reshade::api::command_queue *queue, reshade::api::command_list *cmd);
		bool GetQueueResourceState(reshade::api::device *device, reshade::api::command_queue *queue,
		                           uint64_t resource_handle, uint32_t &usage);
		void ExecuteSecondaryCommandList(reshade::api::command_list *cmd, reshade::api::command_list *secondary);
		void Present(reshade::api::command_queue *queue, reshade::api::swapchain *swapchain);
		void ResetCommandList(reshade::api::command_list *cmd);
		void DestroyDevice(reshade::api::device *device);

	private:
		uint64_t ResolveView(reshade::api::device *device, reshade::api::resource_view view,
		                     bool depth_stencil);
		void LogFirstUse(ResourceInfo &info, bool depth_stencil);

		std::mutex mutex_;
		std::unordered_map<ResourceKey, ResourceInfo, ResourceKeyHash> resources_;
		std::unordered_map<ResourceKey, ResourceViewInfo, ResourceKeyHash> views_;
		std::unordered_map<ResourceKey, std::unordered_map<uint64_t, uint64_t>, ResourceKeyHash> descriptor_table_constant_buffers_;
		std::unordered_map<ResourceKey, std::unordered_map<uint64_t, TableShaderResourceEntry>, ResourceKeyHash> descriptor_table_shader_resources_;
		std::unordered_map<uint64_t, CommandTargets> command_targets_;
		std::unordered_map<uint64_t, reshade::api::device *> command_owners_;
		// Explicit resource states are command-list-local: different lists can be
		// recorded concurrently and may describe different points in the frame.
		std::unordered_map<uint64_t, std::unordered_map<uint64_t, uint32_t>> command_resource_states_;
		std::unordered_map<reshade::api::command_queue *, reshade::api::device *> queue_owners_;
		std::unordered_map<reshade::api::command_queue *, std::unordered_map<uint64_t, uint32_t>> queue_resource_states_;
		std::unordered_map<uint64_t, std::vector<CommandConstantBufferBinding>> command_constant_buffers_;
		std::unordered_map<uint64_t, std::vector<CommandShaderResourceBinding>> command_shader_resources_;
		std::unordered_map<uint64_t, std::unordered_set<uint64_t>> command_rendered_targets_;
		std::unordered_map<reshade::api::device *, std::unordered_map<uint64_t, uint64_t>> pending_frame_draws_;
		std::unordered_map<reshade::api::device *,
			std::unordered_map<uint64_t, std::unordered_map<uint64_t, uint64_t>>> pending_frame_target_constant_buffers_;
		std::unordered_map<reshade::api::device *, std::unordered_set<uint64_t>> pending_frame_shader_reads_;
		std::unordered_map<reshade::api::device *, uint64_t> frame_counters_;
	};

	void OnSceneTargetBufferBindings(reshade::api::device *device,
	                                 const std::vector<TargetBufferObservation> &observations);

	ResourceTracker &GetResourceTracker();

	void OnInitResource(reshade::api::device *device, const reshade::api::resource_desc &desc,
	                    const reshade::api::subresource_data *initial_data,
	                    reshade::api::resource_usage initial_state, reshade::api::resource resource);
	void OnDestroyResource(reshade::api::device *device, reshade::api::resource resource);
	void OnInitResourceView(reshade::api::device *device, reshade::api::resource resource, reshade::api::resource_usage usage_type, const reshade::api::resource_view_desc &desc, reshade::api::resource_view view);
	void OnDestroyResourceView(reshade::api::device *device, reshade::api::resource_view view);
	void OnBindRenderTargets(reshade::api::command_list *cmd, uint32_t count,
	                         const reshade::api::resource_view *rtvs, reshade::api::resource_view dsv);
	bool OnDraw(reshade::api::command_list *cmd, uint32_t vertices, uint32_t instances, uint32_t first_vertex, uint32_t first_instance);
	bool OnDrawIndexed(reshade::api::command_list *cmd, uint32_t indices, uint32_t instances, uint32_t first_index, int32_t vertex_offset, uint32_t first_instance);
	bool OnDrawIndirect(reshade::api::command_list *cmd, reshade::api::indirect_command type, reshade::api::resource argument_buffer, uint64_t offset, uint32_t draw_count, uint32_t stride);
	void OnPushDescriptors(reshade::api::command_list *cmd, reshade::api::shader_stage stages,
	                      reshade::api::pipeline_layout layout, uint32_t layout_param,
	                      const reshade::api::descriptor_table_update &update);
	bool OnUpdateDescriptorTables(reshade::api::device *device, uint32_t count,
	                              const reshade::api::descriptor_table_update *updates);
	bool OnCopyDescriptorTables(reshade::api::device *device, uint32_t count,
	                            const reshade::api::descriptor_table_copy *copies);
	void OnBindDescriptorTables(reshade::api::command_list *cmd, reshade::api::shader_stage stages,
	                            reshade::api::pipeline_layout layout, uint32_t first, uint32_t count,
	                            const reshade::api::descriptor_table *tables,
	                            uint32_t dynamic_offset_count, const uint32_t *dynamic_offsets);
	void OnBarrier(reshade::api::command_list *cmd, uint32_t count,
	               const reshade::api::resource *resources,
	               const reshade::api::resource_usage *old_states,
	               const reshade::api::resource_usage *new_states);
	void OnExecuteCommandList(reshade::api::command_queue *queue, reshade::api::command_list *cmd);
	void OnExecuteSecondaryCommandList(reshade::api::command_list *cmd, reshade::api::command_list *secondary);
	void OnPresent(reshade::api::command_queue *queue, reshade::api::swapchain *swapchain);
	void OnResetCommandList(reshade::api::command_list *cmd);
	void OnDestroyDevice(reshade::api::device *device);
}
