#include "core/execution_engine.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <optional>
#include <thread>
#include <unordered_set>

#include "core/ggml_extend_backend.h"
#include "core/ggml_tensor_utils.h"
#include "core/layer_split_partition.h"
#include "core/segment_graph_bindings.h"
#include "core/segment_weight_pipeline.h"
#include "core/tensor_ggml.hpp"
#include "core/util.h"
#include "ggml-alloc.h"

std::shared_ptr<sd::ExecutionEngine> DeviceResidencyManager::execution_engine() {
    if (execution_engine_ == nullptr) {
        execution_engine_ = std::make_shared<sd::ExecutionEngine>(this);
    }
    return execution_engine_;
}

namespace sd {
    class GraphExecution {
        ExecutionEngine& engine_;
        ExecutionSession& session_;
        const ComputeTask& task_;
        std::shared_ptr<DeviceResidencyManager> manager_;
        std::unordered_set<const ggml_tensor*> params_tensor_set_;
        ggml_status last_compute_status_ = GGML_STATUS_FAILED;
        Tensor<float> output_;

        using GraphCutPlan = ggml_graph_cut::Plan;
        ggml_tensor* canonical_param_tensor(ggml_tensor* tensor);
        std::vector<ggml_tensor*> collect_used_param_tensors(ggml_cgraph* graph);
        ggml_backend_t backend_for_weight(const ggml_tensor* tensor) const;
        // Weightless ops follow the most recent weight device. Views must stay
        // unpinned so the scheduler preserves cross-device copies for consumers.
        void pin_multi_device_nodes(ggml_backend_sched_t sched, ggml_cgraph* graph, ggml_cgraph* original_graph = nullptr);
        Tensor<float> read_graph_tensor(ggml_tensor* tensor, const char* label);
        void copy_data_to_backend_tensor(ggml_cgraph* graph);
        const GraphCutPlan& resolve_graph_cut_plan(ggml_cgraph* graph);
        bool assign_graph_cut_layer_split_backends(ggml_cgraph* graph,
                                                   const GraphCutPlan& plan,
                                                   const std::vector<ggml_tensor*>& params);
        // Device that runs each segment of a plan: the layer split assignment of its
        // nodes, or the primary backend for single-device execution.
        std::vector<ggml_backend_t> segment_backends(const GraphCutPlan& plan, ggml_cgraph* graph) const;
        // External outputs are future cut outputs bound to the cut cache; they are
        // measured as pre-allocated on the given backend (the primary backend when null).
        ComputeWorkspace::Measurement measure(ggml_cgraph* graph,
                                              const std::unordered_set<const ggml_tensor*>* external_outputs = nullptr,
                                              ggml_backend_t external_outputs_backend                        = nullptr);
        ComputeWorkspace::Measurement measure_cached(ggml_cgraph* graph,
                                                     const std::vector<uint64_t>& layout,
                                                     size_t slot,
                                                     bool inputs_preallocated,
                                                     const std::unordered_set<const ggml_tensor*>* external_outputs = nullptr,
                                                     ggml_backend_t external_outputs_backend                        = nullptr);
        size_t vram_limit_for(ggml_backend_t backend) const;
        bool preallocate_graph_inputs(ggml_cgraph* graph);
        void clear_cross_step_prefetch();
        std::vector<DeviceMemoryRequest> memory_requests(const std::vector<BackendBufferSize>& sizes,
                                                         const std::map<ggml_backend_t, size_t>& pending_cache_bytes) const;
        bool fits(const std::vector<DeviceMemoryRequest>& requests, const std::vector<ggml_tensor*>& params) const;
        bool execute_segment(ggml_cgraph* graph,
                             int n_threads,
                             ggml_backend_t compute_backend,
                             const std::function<void()>& on_before_compute);
        bool execute_graph(ggml_cgraph* graph, int n_threads, bool no_return, const std::function<bool()>& read_outputs);
        bool is_multi_device() const { return !session_.extra_backends_.empty(); }
        size_t retained_runtime_buffer_bytes(ggml_backend_t backend) const { return session_.resident_bytes(backend); }
        void sync_runtime_residency() { engine_.sync_residency(session_); }

    public:
        GraphExecution(ExecutionEngine& engine, ExecutionSession& session, const ComputeTask& task)
            : engine_(engine), session_(session), task_(task), manager_(session.residency_manager_.lock()) {
            params_tensor_set_.insert(task.weights.begin(), task.weights.end());
            if (manager_ != nullptr) {
                for (int i = 0; i < ggml_graph_cut::leaf_count(task.graph); ++i) {
                    auto* parameter = manager_->resolve_param_tensor(ggml_graph_cut::leaf_tensor(task.graph, i));
                    if (parameter != nullptr) {
                        params_tensor_set_.insert(parameter);
                    }
                }
                for (auto* tensor : params_tensor_set_) {
                    auto* parameter = manager_->resolve_param_tensor(const_cast<ggml_tensor*>(tensor));
                    if (parameter != nullptr) {
                        session_.params_.insert(parameter);
                    }
                }
            }
        }

        ComputeResult run() {
            if (!execute_graph(task_.graph, task_.n_threads, task_.no_return, task_.read_outputs)) {
                return {last_compute_status_, {}};
            }
            return {GGML_STATUS_SUCCESS, std::move(output_)};
        }
    };

    static bool backend_can_allocate_op(ggml_backend_t backend, const ggml_tensor* node) {
        // Vulkan reports a preferred allocation chunk size, not a hard tensor limit.
        if (sd_backend_is(backend, "Vulkan")) {
            return true;
        }
        auto buft       = ggml_backend_get_default_buffer_type(backend);
        size_t max_size = ggml_backend_buft_get_max_size(buft);
        if (max_size == SIZE_MAX) {
            return true;
        }
        size_t alignment = ggml_backend_buft_get_alignment(buft);
        max_size -= max_size % alignment;
        if (ggml_backend_buft_get_alloc_size(buft, node) > max_size) {
            return false;
        }
        // Cross-backend copies must also fit the destination's allocation limit.
        for (auto src : node->src) {
            if (src != nullptr && ggml_backend_buft_get_alloc_size(buft, src) > max_size) {
                return false;
            }
        }
        return true;
    }

    static size_t add_bytes(size_t a, size_t b) {
        return b > SIZE_MAX - a ? SIZE_MAX : a + b;
    }

    ggml_tensor* GraphExecution::canonical_param_tensor(ggml_tensor* tensor) {
        for (auto* current = tensor; current != nullptr; current = current->view_src) {
            if (params_tensor_set_.count(current) != 0)
                return current;
        }
        return nullptr;
    }

    std::vector<ggml_tensor*> GraphExecution::collect_used_param_tensors(ggml_cgraph* gf) {
        std::vector<ggml_tensor*> used_params;
        if (gf == nullptr || params_tensor_set_.empty()) {
            return used_params;
        }

        std::unordered_set<const ggml_tensor*> seen_params;
        const int n_leafs = sd::ggml_graph_cut::leaf_count(gf);
        seen_params.reserve(static_cast<size_t>(n_leafs));
        for (int i = 0; i < n_leafs; ++i) {
            ggml_tensor* leaf       = sd::ggml_graph_cut::leaf_tensor(gf, i);
            ggml_tensor* param_leaf = canonical_param_tensor(leaf);
            if (param_leaf != nullptr &&
                seen_params.insert(param_leaf).second) {
                used_params.push_back(param_leaf);
            }
        }
        return used_params;
    }

    ggml_backend_t GraphExecution::backend_for_weight(const ggml_tensor* tensor) const {
        if (tensor == nullptr || tensor->buffer == nullptr) {
            return nullptr;
        }
        if (ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            ggml_backend_buffer_is_host(tensor->buffer)) {
            return nullptr;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
        if (dev == nullptr) {
            return nullptr;
        }
        if (ggml_backend_get_device(session_.backend_) == dev) {
            return session_.backend_;
        }
        for (ggml_backend_t backend : session_.extra_backends_) {
            if (ggml_backend_get_device(backend) == dev) {
                return backend;
            }
        }
        return nullptr;
    }

    void GraphExecution::pin_multi_device_nodes(ggml_backend_sched_t sched, ggml_cgraph* gf, ggml_cgraph* original_graph) {
        if (sched == nullptr || gf == nullptr) {
            return;
        }
        ggml_backend_t current  = session_.backend_;
        const int n_nodes       = ggml_graph_n_nodes(gf);
        const bool multi_device = is_multi_device();
        for (int i = 0; i < n_nodes; i++) {
            ggml_tensor* node = ggml_graph_node(gf, i);
            if (multi_device) {
                auto node_assignment = session_.node_assignments_.find(original_graph == nullptr ? node : ggml_graph_node(original_graph, i));
                if (node_assignment != session_.node_assignments_.end()) {
                    current = node_assignment->second;
                } else {
                    for (auto* source : node->src) {
                        auto weight_backend = backend_for_weight(source);
                        if (weight_backend != nullptr) {
                            current = weight_backend;
                        }
                    }
                }
            }
            // In-place ops are views of their source: pinning them elsewhere would
            // run the kernel on one device over the other device's memory.
            if (node->view_src != nullptr || node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW ||
                node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) {
                continue;
            }
            if (!backend_can_allocate_op(current, node)) {
                auto cpu = session_.workspace_.cpu_backend();
                if (cpu != nullptr && ggml_backend_supports_op(cpu, node)) {
                    ggml_backend_sched_set_tensor_backend(sched, node, cpu);
                }
            } else if (ggml_backend_supports_op(current, node)) {
                ggml_backend_sched_set_tensor_backend(sched, node, current);
            }
        }
    }

    Tensor<float> GraphExecution::read_graph_tensor(ggml_tensor* tensor, const char* label) {
        if (tensor == nullptr) {
            LOG_ERROR("%s %s tensor is null", task_.description.c_str(), label);
            return {};
        }
        if (tensor->type != GGML_TYPE_F32) {
            LOG_ERROR("%s %s tensor type mismatch: got %s",
                      task_.description.c_str(),
                      label,
                      ggml_type_name(tensor->type));
            return {};
        }
        ggml_backend_buffer_t buf = sd::ggml_graph_cut::tensor_buffer(tensor);
        if (buf == nullptr) {
            LOG_ERROR("%s %s tensor buffer missing: name=%s op=%s buffer=%p view_src=%p view_src_buffer=%p data=%p",
                      task_.description.c_str(),
                      label,
                      tensor->name[0] != '\0' ? tensor->name : "<unnamed>",
                      ggml_op_name(tensor->op),
                      tensor->buffer,
                      tensor->view_src,
                      tensor->view_src ? tensor->view_src->buffer : nullptr,
                      tensor->data);
            return {};
        }

        return sd::make_sd_tensor_from_ggml<float>(tensor);
    }

    void GraphExecution::copy_data_to_backend_tensor(ggml_cgraph* gf) {
        GGML_ASSERT(gf != nullptr);
        std::unordered_set<const ggml_tensor*> graph_tensor_set;
        const int n_leafs = sd::ggml_graph_cut::leaf_count(gf);
        const int n_nodes = ggml_graph_n_nodes(gf);
        graph_tensor_set.reserve(static_cast<size_t>(n_leafs + n_nodes));
        for (int i = 0; i < n_leafs; ++i) {
            graph_tensor_set.insert(sd::ggml_graph_cut::leaf_tensor(gf, i));
        }
        for (int i = 0; i < n_nodes; ++i) {
            graph_tensor_set.insert(ggml_graph_node(gf, i));
        }

        for (auto& kv : task_.inputs) {
            auto tensor = kv.first;
            auto data   = kv.second;
            if (tensor == nullptr || data == nullptr) {
                continue;
            }
            const char* name = ggml_get_name(tensor);
            if (graph_tensor_set.find(tensor) == graph_tensor_set.end() ||
                session_.uploaded_inputs_.find(tensor) != session_.uploaded_inputs_.end()) {
                continue;
            }
            if (tensor->buffer == nullptr) {
                LOG_WARN("%s skip backend tensor copy: tensor buffer not set, name='%s', ne=[%lld,%lld,%lld,%lld], type=%s",
                         task_.description.c_str(),
                         name != nullptr ? name : "",
                         (long long)tensor->ne[0],
                         (long long)tensor->ne[1],
                         (long long)tensor->ne[2],
                         (long long)tensor->ne[3],
                         ggml_type_name(tensor->type));
                continue;
            }

            ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
            if (buf == nullptr) {
                LOG_WARN("%s graph exec skip tensor copy: name=%s op=%s reason=buffer_not_set data=%p view_src=%p view_src_buffer=%p",
                         task_.description.c_str(),
                         tensor && tensor->name[0] != '\0' ? tensor->name : "<unnamed>",
                         tensor ? ggml_op_name(tensor->op) : "<null>",
                         data,
                         tensor ? tensor->view_src : nullptr,
                         (tensor && tensor->view_src) ? tensor->view_src->buffer : nullptr);
                continue;
            }

            ggml_backend_tensor_set(tensor, data, 0, ggml_nbytes(tensor));
        }
    }

    const GraphExecution::GraphCutPlan& GraphExecution::resolve_graph_cut_plan(ggml_cgraph* gf) {
        GGML_ASSERT(gf != nullptr);
        return sd::ggml_graph_cut::resolve_plan(session_.backend_,
                                                gf,
                                                &session_.plan_cache_,
                                                params_tensor_set_,
                                                task_.description.c_str());
    }

    bool GraphExecution::assign_graph_cut_layer_split_backends(ggml_cgraph* gf,
                                                               const GraphCutPlan& plan,
                                                               const std::vector<ggml_tensor*>& params) {
        session_.node_assignments_.clear();
        if (!session_.layer_split_enabled_) {
            return true;
        }
        if (!is_multi_device()) {
            LOG_ERROR("%s graph-cut layer split requires multiple runtime backends", task_.description.c_str());
            return false;
        }

        const int n_nodes          = ggml_graph_n_nodes(gf);
        const bool params_assigned = std::all_of(params.begin(), params.end(), [&](ggml_tensor* param) {
            return param == nullptr || session_.weight_assignments_.count(param) != 0;
        });
        if (params_assigned && !plan.layout.empty() && plan.layout == session_.layer_split_layout_ &&
            session_.layer_split_node_backends_.size() == static_cast<size_t>(n_nodes)) {
            for (int i = 0; i < n_nodes; ++i) {
                if (session_.layer_split_node_backends_[i] != nullptr) {
                    session_.node_assignments_[ggml_graph_node(gf, i)] = session_.layer_split_node_backends_[i];
                }
            }
            return true;
        }
        session_.invalidate_layer_split_cache();
        auto cache_assignments = [&]() {
            session_.layer_split_layout_ = plan.layout;
            session_.layer_split_node_backends_.assign(static_cast<size_t>(std::max(n_nodes, 0)), nullptr);
            for (int i = 0; i < n_nodes; ++i) {
                auto entry = session_.node_assignments_.find(ggml_graph_node(gf, i));
                if (entry != session_.node_assignments_.end()) {
                    session_.layer_split_node_backends_[static_cast<size_t>(i)] = entry->second;
                }
            }
        };

        auto manager = manager_;
        if (manager == nullptr) {
            LOG_ERROR("%s weight manager is not set for graph-cut layer split", task_.description.c_str());
            return false;
        }

        if (!plan.valid || !plan.has_cuts || plan.segments.size() <= 1) {
            if (!params.empty() &&
                !manager->assign_compute_backend(params, session_.backend_)) {
                LOG_ERROR("%s graph-cut layer split failed to assign unmarked graph params to %s",
                          task_.description.c_str(),
                          sd::layer_split_backend_device_display_name(session_.backend_).c_str());
                return false;
            }
            for (ggml_tensor* param : params) {
                if (param != nullptr) {
                    session_.weight_assignments_[param] = session_.backend_;
                }
            }
            for (int i = 0; i < n_nodes; i++) {
                ggml_tensor* node = ggml_graph_node(gf, i);
                if (node != nullptr) {
                    session_.node_assignments_[node] = session_.backend_;
                }
            }
            if (!session_.primary_notice_logged_) {
                LOG_WARN("%s graph-cut layer split: graph has no mark_graph_cut segments; using primary backend %s for %zu graph params",
                         task_.description.c_str(),
                         sd::layer_split_backend_device_display_name(session_.backend_).c_str(),
                         params.size());
                session_.primary_notice_logged_ = true;
            } else {
                LOG_VERBOSE("%s graph-cut layer split: graph has no mark_graph_cut segments; using primary backend %s for %zu graph params",
                            task_.description.c_str(),
                            sd::layer_split_backend_device_display_name(session_.backend_).c_str(),
                            params.size());
            }
            cache_assignments();
            return true;
        }

        std::vector<ggml_backend_t> split_backends;
        split_backends.reserve(session_.extra_backends_.size() + 1);
        split_backends.push_back(session_.backend_);
        for (ggml_backend_t backend : session_.extra_backends_) {
            if (backend != nullptr) {
                split_backends.push_back(backend);
            }
        }

        sd::GraphCutLayerSplitAssignment assignment;
        auto canonicalize_param = [this](ggml_tensor* tensor) {
            return canonical_param_tensor(tensor);
        };
        if (!sd::partition_graph_cut_layer_split(task_.description.c_str(),
                                                 gf,
                                                 plan,
                                                 split_backends,
                                                 session_.backend_limits_,
                                                 session_.max_backend_bytes_,
                                                 session_.weight_assignments_,
                                                 canonicalize_param,
                                                 session_.layer_split_policy_,
                                                 &assignment)) {
            return false;
        }

        for (size_t i = 0; i < split_backends.size(); i++) {
            if (assignment.tensors_by_backend[i].empty()) {
                continue;
            }
            if (!manager->assign_compute_backend(assignment.tensors_by_backend[i], split_backends[i])) {
                LOG_ERROR("%s graph-cut layer split failed to assign params to %s",
                          task_.description.c_str(),
                          sd::layer_split_backend_device_display_name(split_backends[i]).c_str());
                return false;
            }
        }

        session_.node_assignments_ = std::move(assignment.node_assignments);
        sd::log_graph_cut_layer_split_assignment(task_.description.c_str(), split_backends, assignment);
        cache_assignments();

        return true;
    }

    ComputeWorkspace::Measurement GraphExecution::measure(ggml_cgraph* graph,
                                                          const std::unordered_set<const ggml_tensor*>* external_outputs,
                                                          ggml_backend_t external_outputs_backend) {
        auto external_backend = [&](const ggml_tensor* tensor) -> ggml_backend_t {
            if (external_outputs != nullptr && external_outputs->count(tensor)) {
                return external_outputs_backend != nullptr ? external_outputs_backend : session_.backend_;
            }
            if (!params_tensor_set_.count(tensor)) {
                return nullptr;
            }
            auto placement = session_.weight_assignments_.find(tensor);
            return placement == session_.weight_assignments_.end() ? session_.backend_ : placement->second;
        };
        auto assign_nodes = [&](ggml_backend_sched_t scheduler, ggml_cgraph* copy) {
            pin_multi_device_nodes(scheduler, copy, graph);
        };
        return session_.workspace_.measure(graph, external_backend, assign_nodes, !is_multi_device());
    }

    ComputeWorkspace::Measurement GraphExecution::measure_cached(ggml_cgraph* graph,
                                                                 const std::vector<uint64_t>& layout,
                                                                 size_t slot,
                                                                 bool inputs_preallocated,
                                                                 const std::unordered_set<const ggml_tensor*>* external_outputs,
                                                                 ggml_backend_t external_outputs_backend) {
        if (layout.empty()) {
            return measure(graph, external_outputs, external_outputs_backend);
        }
        if (layout != session_.measurement_layout_) {
            session_.invalidate_measurements();
            session_.measurement_layout_              = layout;
            session_.measurement_inputs_preallocated_ = inputs_preallocated;
        }
        std::optional<ComputeWorkspace::Measurement>* entry = &session_.full_measurement_;
        if (slot != SIZE_MAX) {
            // Segment measurements exclude inputs that were uploaded up front.
            if (inputs_preallocated != session_.measurement_inputs_preallocated_) {
                session_.segment_measurements_.clear();
                session_.measurement_inputs_preallocated_ = inputs_preallocated;
            }
            if (session_.segment_measurements_.size() <= slot) {
                session_.segment_measurements_.resize(slot + 1);
            }
            entry = &session_.segment_measurements_[slot];
        }
        if (!entry->has_value() || (*entry)->buffers.empty()) {
            *entry = measure(graph, external_outputs, external_outputs_backend);
        }
        return **entry;
    }

    size_t GraphExecution::vram_limit_for(ggml_backend_t backend) const {
        size_t limit = session_.max_backend_bytes_;
        if (is_multi_device()) {
            size_t index = 0;
            if (backend != session_.backend_) {
                auto position = std::find(session_.extra_backends_.begin(), session_.extra_backends_.end(), backend);
                index         = static_cast<size_t>(position - session_.extra_backends_.begin()) + 1;
            }
            if (index < session_.backend_limits_.size()) {
                limit = session_.backend_limits_[index];
            }
        }
        return limit;
    }

    bool GraphExecution::preallocate_graph_inputs(ggml_cgraph* graph) {
        session_.free_graph_inputs();
        if (graph == nullptr || sd_backend_is_cpu(session_.backend_) || task_.inputs.empty()) {
            return false;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(session_.backend_);
        if (buft == nullptr) {
            return false;
        }
        const size_t alignment = ggml_backend_buft_get_alignment(buft);
        const size_t max_size  = ggml_backend_buft_get_max_size(buft);
        std::vector<std::pair<ggml_tensor*, const void*>> inputs;
        size_t total      = 0;
        const int n_leafs = sd::ggml_graph_cut::leaf_count(graph);
        for (int i = 0; i < n_leafs; ++i) {
            ggml_tensor* leaf = sd::ggml_graph_cut::leaf_tensor(graph, i);
            if (leaf == nullptr || leaf->buffer != nullptr || leaf->data != nullptr || leaf->view_src != nullptr) {
                continue;
            }
            auto entry = task_.inputs.find(leaf);
            if (entry == task_.inputs.end() || entry->second == nullptr) {
                continue;
            }
            const size_t size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, leaf), alignment);
            if (max_size > 0 && size > max_size - std::min(total, max_size)) {
                return false;
            }
            total += size;
            inputs.push_back({leaf, entry->second});
        }
        if (inputs.empty()) {
            return false;
        }
        total = add_bytes(total, alignment);
        DeviceMemoryRequest request{session_.backend_, session_.owner_id(), total,
                                    retained_runtime_buffer_bytes(session_.backend_), vram_limit_for(session_.backend_)};
        if (!fits({request}, {})) {
            return false;
        }
        ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, total);
        if (buffer == nullptr) {
            return false;
        }
        ggml_tallocr allocator = ggml_tallocr_new(buffer);
        for (const auto& input : inputs) {
            if (ggml_tallocr_alloc(&allocator, input.first) != GGML_STATUS_SUCCESS) {
                for (const auto& bound : inputs) {
                    bound.first->buffer = nullptr;
                    bound.first->data   = nullptr;
                    bound.first->extra  = nullptr;
                }
                ggml_backend_buffer_free(buffer);
                session_.uploaded_inputs_.clear();
                return false;
            }
            ggml_backend_tensor_set(input.first, input.second, 0, ggml_nbytes(input.first));
            session_.uploaded_inputs_.insert(input.first);
        }
        session_.input_buffer_ = buffer;
        sync_runtime_residency();
        LOG_DEBUG("%s uploaded %zu graph inputs (%.2f MB) once for segmented execution",
                  task_.description.c_str(), inputs.size(), total / (1024.0 * 1024.0));
        return true;
    }

    void GraphExecution::clear_cross_step_prefetch() {
        if (session_.cross_step_prefetch_segment_ != SIZE_MAX && manager_ != nullptr) {
            manager_->clear_prefetched_params(session_.owner_id());
        }
        session_.reset_cross_step_prefetch();
    }

    std::vector<DeviceMemoryRequest> GraphExecution::memory_requests(
        const std::vector<BackendBufferSize>& sizes,
        const std::map<ggml_backend_t, size_t>& pending_cache_bytes) const {
        std::vector<DeviceMemoryRequest> requests;
        for (const auto& size : sizes) {
            const size_t retained    = retained_runtime_buffer_bytes(size.backend);
            const size_t reusable    = session_.workspace_.bytes(size.backend);
            const auto cache_entry   = pending_cache_bytes.find(size.backend);
            const size_t cache_bytes = cache_entry == pending_cache_bytes.end() ? 0 : cache_entry->second;
            const size_t pending     = add_bytes(size.bytes > reusable ? size.bytes - reusable : 0, cache_bytes);
            requests.push_back({size.backend, session_.owner_id(), pending,
                                retained, vram_limit_for(size.backend)});
        }
        return requests;
    }

    std::vector<ggml_backend_t> GraphExecution::segment_backends(const GraphCutPlan& plan, ggml_cgraph* gf) const {
        std::vector<ggml_backend_t> backends(plan.segments.size(), session_.backend_);
        if (!is_multi_device() || session_.node_assignments_.empty() || gf == nullptr) {
            return backends;
        }
        const int n_nodes    = ggml_graph_n_nodes(gf);
        auto find_assignment = [&](const std::vector<int>& node_indices, ggml_backend_t* backend) {
            for (int node_index : node_indices) {
                if (node_index < 0 || node_index >= n_nodes) {
                    continue;
                }
                auto assignment = session_.node_assignments_.find(ggml_graph_node(gf, node_index));
                if (assignment != session_.node_assignments_.end() && assignment->second != nullptr) {
                    *backend = assignment->second;
                    return true;
                }
            }
            return false;
        };
        for (size_t index = 0; index < plan.segments.size(); ++index) {
            // Cut outputs belong to exactly one segment; internal nodes can be
            // shared prelude work that stays unassigned.
            if (!find_assignment(plan.segments[index].output_node_indices, &backends[index])) {
                find_assignment(plan.segments[index].internal_node_indices, &backends[index]);
            }
        }
        return backends;
    }

    bool GraphExecution::fits(const std::vector<DeviceMemoryRequest>& requests,
                              const std::vector<ggml_tensor*>& params) const {
        auto manager = manager_;
        if (manager == nullptr) {
            return params.empty();
        }
        for (const auto& request : requests) {
            if (!manager->fits_compute_backend_capacity(request, params)) {
                return false;
            }
        }
        return true;
    }

    bool GraphExecution::execute_segment(ggml_cgraph* graph,
                                         int n_threads,
                                         ggml_backend_t compute_backend,
                                         const std::function<void()>& on_before_compute) {
        if (sd_backend_is_cpu(session_.backend_)) {
            sd_backend_cpu_set_n_threads(session_.backend_, n_threads);
        }
        if (session_.workspace_.cpu_backend() != nullptr) {
            sd_backend_cpu_set_n_threads(session_.workspace_.cpu_backend(), n_threads);
        }
        auto scheduler = session_.workspace_.scheduler();
        GGML_ASSERT(scheduler != nullptr);
        ggml_backend_sched_set_eval_callback(scheduler, sd_get_backend_eval_callback(), sd_get_backend_eval_callback_data());
#ifndef SD_USE_UPSTREAM_GGML
        // The hook fires when the segment's device starts computing; a segment that
        // never reaches that device still submits once its work has been issued.
        struct BeforeComputeCallback {
            ggml_backend_t backend;
            const std::function<void()>& callback;
            bool invoked = false;
        } before_compute{compute_backend != nullptr ? compute_backend : session_.backend_, on_before_compute};
        ggml_backend_sched_set_compute_callback(
            scheduler, [](ggml_backend_t backend, void* data) {
                auto& hook = *static_cast<BeforeComputeCallback*>(data);
                if (backend == hook.backend && !hook.invoked) {
                    hook.invoked = true;
                    hook.callback();
                }
            },
            &before_compute);
        const auto status = ggml_backend_sched_graph_compute_async(scheduler, graph);
        ggml_backend_sched_set_compute_callback(scheduler, nullptr, nullptr);
        if (!before_compute.invoked) {
            on_before_compute();
        }
#else
        on_before_compute();
        const auto status = ggml_backend_sched_graph_compute_async(scheduler, graph);
#endif
        session_.workspace_.synchronize();
        if (status != GGML_STATUS_SUCCESS) {
            last_compute_status_ = status;
            LOG_ERROR("%s compute failed: %s", task_.description.c_str(), ggml_status_to_string(status));
            return false;
        }
        const std::string description = task_.description;
        if (!task_.debug_tensors.empty()) {
            std::unordered_set<const ggml_tensor*> graph_tensors;
            const int leaf_count = ggml_graph_cut::leaf_count(graph);
            const int node_count = ggml_graph_n_nodes(graph);
            graph_tensors.reserve(static_cast<size_t>(leaf_count + node_count));
            for (int index = 0; index < leaf_count; ++index) {
                graph_tensors.insert(ggml_graph_cut::leaf_tensor(graph, index));
            }
            for (int index = 0; index < node_count; ++index) {
                graph_tensors.insert(ggml_graph_node(graph, index));
            }

            for (const auto& entry : task_.debug_tensors) {
                ggml_tensor* tensor = entry.first;
                if (tensor == nullptr || graph_tensors.find(tensor) == graph_tensors.end()) {
                    continue;
                }
                ggml_backend_buffer_t buffer =
                    tensor->view_src != nullptr ? tensor->view_src->buffer : tensor->buffer;
                if (buffer == nullptr) {
                    LOG_WARN("%s skip debug tensor '%s': tensor buffer not set",
                             description.c_str(),
                             entry.second.c_str());
                    continue;
                }
                if (tensor->type != GGML_TYPE_F32) {
                    LOG_WARN("%s skip debug tensor '%s': only GGML_TYPE_F32 is supported, got %s",
                             description.c_str(),
                             entry.second.c_str(),
                             ggml_type_name(tensor->type));
                    continue;
                }
                auto debug_tensor = make_sd_tensor_from_ggml<float>(tensor);
                print_sd_tensor(debug_tensor, false, entry.second.c_str());
            }
        }

        return true;
    }

    bool GraphExecution::execute_graph(ggml_cgraph* graph, int n_threads, bool no_return, const std::function<bool()>& read_outputs) {
        struct PhaseTiming {
            int64_t measure  = 0;
            int64_t weights  = 0;
            int64_t activate = 0;
            int64_t capacity = 0;
            int64_t prepare  = 0;
            int64_t alloc    = 0;
            int64_t upload   = 0;
            int64_t prefetch = 0;
            int64_t compute  = 0;
            int64_t capture  = 0;
        } timing;
        const int64_t graph_start = ggml_time_us();
        int64_t phase_start       = graph_start;
        auto lap                  = [&phase_start](int64_t& bucket) {
            const int64_t now = ggml_time_us();
            bucket += now - phase_start;
            phase_start = now;
        };

        const auto params       = collect_used_param_tensors(graph);
        const auto& cached_plan = resolve_graph_cut_plan(graph);
        if (!assign_graph_cut_layer_split_backends(graph, cached_plan, params)) {
            return false;
        }
        auto manager = manager_;
        // Multi-device graphs segment too: each segment runs on the device holding
        // its weights and the scheduler copies the residual stream at range
        // boundaries, so a split module can stream weights that do not fit resident.
        const bool can_segment = !sd_backend_is_cpu(session_.backend_) &&
                                 manager != nullptr && manager->segmented_compute_enabled() &&
                                 cached_plan.valid && cached_plan.has_cuts && cached_plan.segments.size() > 1;
        // An empty workspace request is a lower bound on the full graph's memory demand.
        std::vector<BackendBufferSize> lower_bound{{session_.backend_, 0}};
        for (ggml_backend_t backend : session_.extra_backends_) {
            lower_bound.push_back({backend, 0});
        }
        bool segmented = can_segment && !fits(memory_requests(lower_bound, {}), params);
        ComputeWorkspace::Measurement full_measurement;
        if (!segmented) {
            full_measurement = measure_cached(graph, cached_plan.layout, SIZE_MAX, false);
            if (full_measurement.buffers.empty()) {
                last_compute_status_ = GGML_STATUS_ALLOC_FAILED;
                return false;
            }
            if (can_segment) {
                // Planning headroom absorbs allocation estimate drift; execution keeps the normal limits.
                constexpr size_t planning_headroom = 128ULL * 1024ULL * 1024ULL;
                auto requests                      = memory_requests(full_measurement.buffers, {{session_.backend_, session_.cache_.pending_bytes(graph)}});
                for (auto& request : requests) {
                    request.pending_allocation_bytes = add_bytes(request.pending_allocation_bytes, planning_headroom);
                }
                segmented = !fits(requests, params);
            }
        }
        lap(timing.measure);
        ggml_graph_cut::Plan monolithic_plan;
        if (!segmented) {
            monolithic_plan.segments.emplace_back();
            auto& segment               = monolithic_plan.segments.back();
            segment.group_name          = "graph";
            segment.compute_buffer_size = cached_plan.compute_buffer_size;
            segment.internal_node_indices.reserve(ggml_graph_n_nodes(graph));
            segment.input_refs.reserve(ggml_graph_cut::leaf_count(graph));
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                segment.internal_node_indices.push_back(i);
            }
            for (int i = 0; i < ggml_graph_cut::leaf_count(graph); ++i) {
                auto tensor = ggml_graph_cut::leaf_tensor(graph, i);
                ggml_graph_cut::Segment::InputRef input;
                input.leaf_index = i;
                input.type       = canonical_param_tensor(tensor) != nullptr
                                       ? ggml_graph_cut::Segment::INPUT_PARAM
                                       : ggml_graph_cut::Segment::INPUT_EXTERNAL;
                segment.input_refs.push_back(input);
            }
        }
        const auto& plan            = segmented ? cached_plan : monolithic_plan;
        const bool segments_changed = plan.segments.size() != session_.logged_segment_count_;
        if (segments_changed && (segmented || session_.logged_segment_count_ > 1)) {
            LOG_VERBOSE("%s using %zu segment%s", task_.description.c_str(),
                        plan.segments.size(), plan.segments.size() == 1 ? "" : "s");
        }
        const std::vector<ggml_backend_t> plan_segment_backends = segment_backends(plan, graph);
        if (segmented && segments_changed && is_multi_device()) {
            std::map<ggml_backend_t, size_t> segments_per_backend;
            for (ggml_backend_t backend : plan_segment_backends) {
                segments_per_backend[backend]++;
            }
            std::string placement;
            for (const auto& entry : segments_per_backend) {
                placement += sd_format("%s%s: %zu", placement.empty() ? "" : ", ",
                                       ggml_backend_name(entry.first), entry.second);
            }
            LOG_INFO("%s streaming %zu segments across %zu devices (%s)", task_.description.c_str(),
                     plan.segments.size(), segments_per_backend.size(), placement.c_str());
        }
        // Inputs are uploaded before the bindings capture their buffers, so every
        // segment reuses the same device copy instead of re-uploading it.
        const bool inputs_preallocated = segmented && preallocate_graph_inputs(graph);
        lap(timing.upload);
        SegmentGraphBindings bindings(session_.cut_cache_, plan, graph);
        SegmentWeightPipeline weights(manager, session_.backend_, session_.owner_id(),
                                      graph, plan, params_tensor_set_,
                                      segmented && manager != nullptr && manager->prefetch_enabled(),
                                      plan_segment_backends,
                                      segmented);
        if (session_.cross_step_prefetch_segment_ != SIZE_MAX) {
            if (segmented && session_.cross_step_layout_ == cached_plan.layout) {
                weights.adopt_prefetch(session_.cross_step_prefetch_segment_, std::move(session_.cross_step_prefetch_params_));
                session_.reset_cross_step_prefetch();
            } else {
                clear_cross_step_prefetch();
            }
        }

        std::map<ggml_backend_t, size_t> peak_compute_bytes;
        auto track_compute_buffer = [&](ggml_backend_t backend) {
            if (backend != nullptr) {
                auto& peak = peak_compute_bytes[backend];
                peak       = std::max(peak, session_.workspace_.bytes(backend));
            }
        };
        for (size_t index = 0; index < plan.segments.size(); ++index) {
            const auto& segment = plan.segments[index];
            const bool last     = index + 1 == plan.segments.size();
            auto fail_segment   = [&](const char* phase) {
                LOG_ERROR("%s segment %zu/%zu (%s) failed during %s", task_.description.c_str(),
                          index + 1, plan.segments.size(), segment.group_name.c_str(), phase);
                return false;
            };
            session_.cut_cache_.prune(segment.live_cut_names);
            bindings.reset(segment);
            if (!bindings.bind_cached_inputs(segment, task_.description.c_str())) {
                return fail_segment("input binding");
            }
            ggml_context* segment_context = nullptr;
            auto segment_graph            = segmented
                                                ? ggml_graph_cut::build_segment_graph(graph, segment, &segment_context)
                                                : graph;
            struct SegmentCleanup {
                GraphExecution& runner;
                SegmentWeightPipeline& weights;
                SegmentGraphBindings& bindings;
                ggml_context* context;
                ~SegmentCleanup() {
                    if (!runner.session_.workspace_.segment_end()) {
                        runner.last_compute_status_ = GGML_STATUS_FAILED;
                    }
                    bindings.restore();
                    weights.segment_end();
                    ggml_free(context);
                    runner.sync_runtime_residency();
                }
            } segment_cleanup{*this, weights, bindings, segment_context};

            ggml_backend_t segment_backend = plan_segment_backends[index];
            // Future cut outputs are written straight into the cut cache on the
            // segment's device, so capture has nothing to copy.
            std::unordered_set<const ggml_tensor*> cache_outputs;
            if (segmented) {
                for (int output_index : segment.output_node_indices) {
                    auto tensor = ggml_graph_node(graph, output_index);
                    if (ggml_graph_cut::is_graph_cut_tensor(tensor) && segment.future_cut_names.count(tensor->name) &&
                        GraphCutTensorCache::can_bind_output(segment_backend, tensor)) {
                        cache_outputs.insert(tensor);
                    }
                }
            }
            auto measurement = segmented
                                   ? measure_cached(segment_graph, cached_plan.layout, index, inputs_preallocated,
                                                    &cache_outputs, segment_backend)
                                   : full_measurement;
            lap(timing.measure);
            if (!session_.workspace_.prepare(measurement)) {
                last_compute_status_ = GGML_STATUS_ALLOC_FAILED;
                return fail_segment("workspace preparation");
            }
            auto pending_cache_bytes = [&]() {
                std::map<ggml_backend_t, size_t> bytes;
                bytes[session_.backend_] = session_.cache_.pending_bytes(segment_graph);
                bytes[segment_backend]   = add_bytes(bytes[segment_backend],
                                                     last ? 0 : session_.cut_cache_.estimate_output_bytes(graph, segment, segment_backend));
                return bytes;
            };
            auto new_cache_bytes = pending_cache_bytes();
            auto ensure_capacity = [&]() {
                sync_runtime_residency();
                auto requests = memory_requests(measurement.buffers, new_cache_bytes);
                if (fits(requests, weights.params(index))) {
                    return true;
                }
                if (session_.workspace_.release_excess(measurement)) {
                    sync_runtime_residency();
                    requests = memory_requests(measurement.buffers, new_cache_bytes);
                }
                const bool ready = weights.ensure_segment_capacity(index, requests);
                if (!ready && manager != nullptr) {
                    last_compute_status_ = GGML_STATUS_ALLOC_FAILED;
                }
                return ready;
            };
            std::vector<size_t> reusable_before;
            reusable_before.reserve(measurement.buffers.size());
            for (const auto& size : measurement.buffers) {
                reusable_before.push_back(session_.workspace_.bytes(size.backend));
            }
            if (!weights.segment_start(index, ensure_capacity)) {
                return fail_segment("weight preparation");
            }
            lap(timing.weights);
            timing.activate += weights.last_start_timing().activate_us;
            timing.capacity += weights.last_start_timing().capacity_us;
            timing.prepare += weights.last_start_timing().prepare_us;
            // Preparing weights can execute LoRA graphs and reclaim an idle workspace;
            // only then does the capacity check need to run again.
            bool recheck = false;
            for (size_t i = 0; i < measurement.buffers.size() && !recheck; ++i) {
                recheck = session_.workspace_.bytes(measurement.buffers[i].backend) < reusable_before[i];
            }
            if (recheck) {
                if (!session_.workspace_.prepare(measurement)) {
                    last_compute_status_ = GGML_STATUS_ALLOC_FAILED;
                    return fail_segment("workspace preparation");
                }
                if (!ensure_capacity()) {
                    return fail_segment("workspace capacity check");
                }
            }
            lap(timing.measure);
            if (manager != nullptr) {
                for (const auto& size : measurement.buffers) {
                    if (size.bytes > session_.workspace_.bytes(size.backend)) {
                        manager->trim_reclaimable_memory(size.backend);
                    }
                }
            }
            if (!session_.cut_cache_.bind_outputs(cache_outputs, segment_backend)) {
                last_compute_status_ = GGML_STATUS_ALLOC_FAILED;
                return fail_segment("output cache allocation");
            }
            new_cache_bytes = pending_cache_bytes();
            if (!session_.workspace_.allocate(segment_graph, measurement, [&](ggml_backend_sched_t scheduler, ggml_cgraph* current) {
                    pin_multi_device_nodes(scheduler, current);
                })) {
                last_compute_status_ = GGML_STATUS_ALLOC_FAILED;
                return fail_segment("workspace allocation");
            }
            for (const auto& size : measurement.buffers) {
                track_compute_buffer(size.backend);
            }
            if (session_.workspace_.scheduler() != nullptr) {
                track_compute_buffer(session_.workspace_.cpu_backend());
            }
            lap(timing.alloc);
            copy_data_to_backend_tensor(segment_graph);
            lap(timing.upload);
            weights.enqueue_next(index, memory_requests(measurement.buffers, new_cache_bytes));
            lap(timing.prefetch);
            LOG_DEBUG("%s executing segment %zu/%zu: %s on %s", task_.description.c_str(),
                      index + 1, plan.segments.size(), segment.group_name.c_str(),
                      ggml_backend_name(segment_backend));
            if (!execute_segment(segment_graph, n_threads, segment_backend, [&]() { weights.submit_next(); })) {
                return fail_segment("execution");
            }
            lap(timing.compute);
            auto cache_status = session_.cache_.capture(segment_graph);
            if (cache_status == GGML_STATUS_SUCCESS) {
                cache_status = session_.cut_cache_.capture(graph, segment, task_.description.c_str(), segment_backend);
            }
            if (cache_status != GGML_STATUS_SUCCESS) {
                last_compute_status_ = cache_status;
                return fail_segment("output caching");
            }
            sync_runtime_residency();
            lap(timing.capture);
            if (last) {
                if (read_outputs && !read_outputs()) {
                    return fail_segment("output finalization");
                }
                if (!no_return) {
                    output_ = read_graph_tensor(task_.output, "output");
                    if (output_.empty()) {
                        return fail_segment("output readback");
                    }
                }
            }
            if (!session_.workspace_.segment_end()) {
                last_compute_status_ = GGML_STATUS_FAILED;
                return fail_segment("workspace synchronization");
            }
            // Final outputs and their callbacks may still be views of consumed cuts.
            session_.cut_cache_.prune(segment.future_cut_names);
        }
        weights.take_cross_step_prefetch(&session_.cross_step_prefetch_segment_, &session_.cross_step_prefetch_params_);
        if (session_.cross_step_prefetch_segment_ != SIZE_MAX) {
            session_.cross_step_layout_ = cached_plan.layout;
        }
        if (segments_changed || peak_compute_bytes != session_.logged_compute_bytes_) {
            for (const auto& entry : peak_compute_bytes) {
                LOG_VERBOSE("%s compute buffer size: %.2f MB(%s) on %s (peak across %zu segment%s)",
                            task_.description.c_str(), entry.second / (1024.0 * 1024.0),
                            sd_backend_is_cpu(entry.first) ? "RAM" : "VRAM", ggml_backend_name(entry.first),
                            plan.segments.size(), plan.segments.size() == 1 ? "" : "s");
            }
            session_.logged_compute_bytes_ = std::move(peak_compute_bytes);
            session_.logged_segment_count_ = plan.segments.size();
        }
        LOG_DEBUG("%s graph timing (%zu segment%s): measure %.1f ms, weights %.1f ms (activate %.1f, capacity %.1f, prepare %.1f), alloc %.1f ms, upload %.1f ms, prefetch %.1f ms, compute %.1f ms, capture %.1f ms, total %.1f ms",
                  task_.description.c_str(), plan.segments.size(), plan.segments.size() == 1 ? "" : "s",
                  timing.measure / 1000.0, timing.weights / 1000.0,
                  timing.activate / 1000.0, timing.capacity / 1000.0, timing.prepare / 1000.0,
                  timing.alloc / 1000.0, timing.upload / 1000.0,
                  timing.prefetch / 1000.0, timing.compute / 1000.0, timing.capture / 1000.0,
                  (ggml_time_us() - graph_start) / 1000.0);
        return true;
    }

    ExecutionSession::ExecutionSession(ggml_backend_t backend, const std::shared_ptr<DeviceResidencyManager>& manager)
        : backend_(backend), residency_manager_(manager), cache_(backend), cut_cache_(backend), workspace_(backend) {
        GGML_ASSERT(backend_ != nullptr);
    }

    size_t ExecutionSession::resident_bytes(ggml_backend_t backend) const {
        const auto add = [](size_t a, size_t b) { return b > SIZE_MAX - a ? SIZE_MAX : a + b; };
        // Cut outputs stay on the device of the segment that produced them.
        const auto device = ggml_backend_get_device(backend);
        size_t bytes      = workspace_.bytes(backend);
        bytes             = add(bytes, cache_.resident_bytes(device));
        bytes             = add(bytes, cut_cache_.resident_bytes(device));
        if (backend == backend_ && input_buffer_ != nullptr) {
            bytes = add(bytes, ggml_backend_buffer_get_size(input_buffer_));
        }
        return bytes;
    }

    bool ExecutionSession::uses_backend(ggml_backend_t backend) const {
        if (backend == nullptr) {
            return true;
        }
        const auto device = ggml_backend_get_device(backend);
        if (ggml_backend_get_device(backend_) == device) {
            return true;
        }
        return std::any_of(extra_backends_.begin(), extra_backends_.end(), [&](ggml_backend_t extra) {
            return ggml_backend_get_device(extra) == device;
        });
    }

    void ExecutionSession::invalidate_measurements() {
        measurement_layout_.clear();
        measurement_inputs_preallocated_ = false;
        segment_measurements_.clear();
        full_measurement_.reset();
    }

    void ExecutionSession::invalidate_layer_split_cache() {
        layer_split_layout_.clear();
        layer_split_node_backends_.clear();
        invalidate_measurements();
    }

    void ExecutionSession::free_graph_inputs() {
        for (const ggml_tensor* input : uploaded_inputs_) {
            ggml_tensor* tensor = const_cast<ggml_tensor*>(input);
            tensor->buffer      = nullptr;
            tensor->data        = nullptr;
            tensor->extra       = nullptr;
        }
        uploaded_inputs_.clear();
        if (input_buffer_ != nullptr) {
            ggml_backend_buffer_free(input_buffer_);
            input_buffer_ = nullptr;
        }
    }

    void ExecutionSession::reset_cross_step_prefetch() {
        cross_step_prefetch_segment_ = SIZE_MAX;
        cross_step_prefetch_params_.clear();
        cross_step_layout_.clear();
    }

    void ExecutionSession::set_layer_split_enabled(bool enabled) {
        layer_split_enabled_ = enabled;
        if (!enabled) {
            weight_assignments_.clear();
            node_assignments_.clear();
            primary_notice_logged_ = false;
        }
        invalidate_layer_split_cache();
    }

    void ExecutionSession::set_backend_limits(const std::vector<size_t>& limits) {
        backend_limits_ = limits;
        weight_assignments_.clear();
        node_assignments_.clear();
        primary_notice_logged_ = false;
        invalidate_layer_split_cache();
    }

    void ExecutionSession::set_layer_split_policy(const LayerSplitPolicy& policy) {
        layer_split_policy_ = policy;
        weight_assignments_.clear();
        node_assignments_.clear();
        invalidate_layer_split_cache();
    }

    void ExecutionSession::set_runtime_backends(const std::vector<ggml_backend_t>& backends) {
        extra_backends_.clear();
        for (auto backend : backends) {
            if (backend != nullptr && backend != backend_ &&
                std::find(extra_backends_.begin(), extra_backends_.end(), backend) == extra_backends_.end()) {
                extra_backends_.push_back(backend);
            }
        }
        workspace_.set_extra_backends(extra_backends_);
        weight_assignments_.clear();
        node_assignments_.clear();
        primary_notice_logged_ = false;
        invalidate_layer_split_cache();
    }

    ExecutionEngine::~ExecutionEngine() {
        for (auto& entry : sessions_) {
            end(*entry.second);
        }
    }

    ExecutionSession& ExecutionEngine::create_session(ggml_backend_t backend, const std::shared_ptr<DeviceResidencyManager>& manager) {
        GGML_ASSERT(manager.get() == manager_);
        auto session = std::make_unique<ExecutionSession>(backend, manager);
        auto& result = *session;
        sessions_.emplace(session->owner_id(), std::move(session));
        return result;
    }

    void ExecutionEngine::release_session(ExecutionSession& session) {
        end(session);
        sessions_.erase(session.owner_id());
    }

    bool ExecutionEngine::start(ExecutionSession& session) {
        if (session.started_) {
            return true;
        }
        sd_backend_set_buffer_cache_enabled(session.backend_, true);
        for (auto backend : session.extra_backends_) {
            sd_backend_set_buffer_cache_enabled(backend, true);
        }
        session.workspace_.set_extra_backends(session.extra_backends_);
        if (auto manager = session.residency_manager_.lock()) {
            manager->register_runtime_owner(session.owner_id());
        }
        session.started_ = true;
        return true;
    }

    void ExecutionEngine::end(ExecutionSession& session) {
        GGML_ASSERT(!session.executing_);
        if (!session.started_) {
            return;
        }
        session.workspace_.release();
        session.cache_.clear();
        session.cut_cache_.clear();
        session.free_graph_inputs();
        session.logged_compute_bytes_.clear();
        session.logged_segment_count_ = 0;
        if (auto manager = session.residency_manager_.lock()) {
            manager->clear_prefetched_params(session.owner_id());
            std::vector<ggml_tensor*> params(session.params_.begin(), session.params_.end());
            manager->evict_compute_backend_params(params);
            manager->trim_reclaimable_memory(session.backend_);
            for (auto backend : session.extra_backends_) {
                manager->trim_reclaimable_memory(backend);
            }
            manager->remove_runtime_owner(session.owner_id());
        }
        session.reset_cross_step_prefetch();
        session.params_.clear();
        sd_backend_clear_buffer_cache(session.backend_);
        for (auto backend : session.extra_backends_) {
            sd_backend_clear_buffer_cache(backend);
        }
        session.started_ = false;
    }

    void ExecutionEngine::sync_residency(ExecutionSession& session) {
        if (auto manager = session.residency_manager_.lock()) {
            manager->update_runtime_residency(session.owner_id(), session.backend_, session.resident_bytes(session.backend_));
            for (auto backend : session.extra_backends_) {
                manager->update_runtime_residency(session.owner_id(), backend, session.resident_bytes(backend));
            }
        }
    }

    bool ExecutionEngine::ensure_capacity(
        DeviceResidencyManager& manager,
        const DeviceMemoryRequest& request,
        const std::vector<ggml_tensor*>& required_params,
        const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
        const std::vector<ggml_tensor*>& protected_params) {
        GGML_ASSERT(&manager == manager_);
        auto capacity      = [&]() { return manager.inspect_compute_backend_capacity(request, required_params); };
        const auto initial = capacity();
        if (!initial.valid) {
            return false;
        }
        if (initial.fits()) {
            return true;
        }
        manager.trim_reclaimable_memory(request.compute_backend);
        if (capacity().fits(true)) {
            return true;
        }
        for (auto& entry : sessions_) {
            auto& session = *entry.second;
            // Sessions on other devices may be computing concurrently and must not be touched.
            if (session.owner_id() != request.owner_id && session.uses_backend(request.compute_backend) &&
                session.workspace_.release()) {
                sync_residency(session);
                if (capacity().fits(true)) {
                    return true;
                }
            }
        }
        auto protected_weights = protected_params;
        protected_weights.insert(protected_weights.end(), required_params.begin(), required_params.end());
        auto candidates = manager.evictable_compute_backend_blocks(request.compute_backend, protected_weights);
        std::unordered_map<const ggml_tensor*, size_t> preferred_positions;
        for (size_t index = 0; index < preferred_eviction_order.size(); ++index) {
            for (auto* tensor : preferred_eviction_order[index]) {
                auto* weight = manager.resolve_param_tensor(tensor);
                preferred_positions.emplace(weight != nullptr ? weight : tensor, index);
            }
        }
        auto preferred_position = [&](const WeightResidencyBlock& block) {
            size_t position = 0;
            // A shared allocation follows the last of its members in the eviction order.
            for (auto* tensor : block.tensors) {
                const auto found = preferred_positions.find(tensor);
                if (found == preferred_positions.end()) {
                    return SIZE_MAX;
                }
                position = std::max(position, found->second);
            }
            return position;
        };
        std::stable_sort(candidates.begin(), candidates.end(), [&](const auto& lhs, const auto& rhs) {
            if (lhs.requires_demotion != rhs.requires_demotion) {
                return !lhs.requires_demotion;
            }
            if (!lhs.requires_demotion) {
                const auto left = preferred_position(lhs), right = preferred_position(rhs);
                if (left != right) {
                    return left < right;
                }
                if (left != SIZE_MAX) {
                    return false;
                }
            }
            return lhs.last_use_epoch < rhs.last_use_epoch;
        });
        // Queued prefetches of other owners are cheaper to redo than demoted weights.
        bool prefetch_cancelled = false;
        auto cancel_prefetch    = [&]() {
            if (prefetch_cancelled) {
                return false;
            }
            prefetch_cancelled = true;
            return manager.cancel_other_prefetched_params(request.owner_id, request.compute_backend) &&
                   capacity().fits(true);
        };
        for (const auto& block : candidates) {
            if (block.requires_demotion && cancel_prefetch()) {
                return true;
            }
            if (manager.evict_compute_backend_block(block) && capacity().fits(true)) {
                return true;
            }
        }
        // Evicted staging buffers are pooled for reuse; give them back when that is not enough.
        manager.trim_reclaimable_memory(request.compute_backend);
        if (capacity().fits(true) || cancel_prefetch()) {
            return true;
        }
        auto available = capacity();
        if (available.fits(true)) {
            return true;
        }
        if (sd_backend_is(request.compute_backend, "Vulkan") &&
            available.required_budget_bytes <= available.available_budget_bytes) {
            ggml_backend_synchronize(request.compute_backend);
            sd_backend_clear_buffer_cache(request.compute_backend);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
            do {
                available = capacity();
                if (available.fits(true)) {
                    return true;
                }
                if (available.required_budget_bytes > available.available_budget_bytes) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            } while (std::chrono::steady_clock::now() < deadline);
        }
        available               = manager.inspect_compute_backend_capacity(request, required_params, true);
        const auto device_bytes = available.available_device_bytes == SIZE_MAX
                                      ? std::string("unknown")
                                      : sd_format("%.2f MB", available.available_device_bytes / (1024.0 * 1024.0));
        const auto budget_bytes = available.available_budget_bytes == SIZE_MAX
                                      ? std::string("unlimited")
                                      : sd_format("%.2f MB", available.available_budget_bytes / (1024.0 * 1024.0));
        LOG_WARN("execution engine cannot make enough memory available on %s: need %.2f MB device / %.2f MB budget, available %s device / %s budget",
                 ggml_backend_name(request.compute_backend),
                 available.required_device_bytes / (1024.0 * 1024.0),
                 available.required_budget_bytes / (1024.0 * 1024.0), device_bytes.c_str(), budget_bytes.c_str());
        return false;
    }

    void ExecutionEngine::clear_cache(ExecutionSession& session) {
        session.cache_.clear();
        sync_residency(session);
    }

    void ExecutionEngine::discard_graph(ExecutionSession& session) {
        GGML_ASSERT(!session.executing_);
        session.cache_.graph_end(false);
        session.cut_cache_.clear();
        session.free_graph_inputs();
        session.workspace_.release();
        sync_residency(session);
    }

    ComputeResult ExecutionEngine::execute(ExecutionSession& session, const ComputeTask& task) {
        if (session.executing_ || task.graph == nullptr || !start(session)) {
            return {};
        }
        session.executing_ = true;
        ComputeResult result;
        try {
            GraphExecution execution(*this, session, task);
            result = execution.run();
        } catch (const std::bad_alloc&) {
            result.status = GGML_STATUS_ALLOC_FAILED;
            LOG_ERROR("%s graph allocation failed", task.description.c_str());
        } catch (const std::exception& error) {
            LOG_ERROR("%s graph execution failed on %s: %s", task.description.c_str(),
                      ggml_backend_name(session.backend_), error.what());
        } catch (...) {
            LOG_ERROR("%s graph execution failed on %s: unknown exception", task.description.c_str(),
                      ggml_backend_name(session.backend_));
        }
        if (!session.workspace_.segment_end()) {
            result.status = GGML_STATUS_FAILED;
        }
        // The uploaded inputs belong to the caller's graph, which is released after this call.
        session.free_graph_inputs();
        const bool success = result.status == GGML_STATUS_SUCCESS;
        session.cache_.graph_end(success);
        session.cut_cache_.clear();
        if (!success) {
            result.output = {};
            session.workspace_.release();
        }
        session.executing_ = false;
        sync_residency(session);
        return result;
    }
}
