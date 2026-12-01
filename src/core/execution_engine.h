#ifndef __SD_CORE_EXECUTION_ENGINE_H__
#define __SD_CORE_EXECUTION_ENGINE_H__

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/compute_workspace.h"
#include "core/ggml_graph_cut.h"
#include "core/runner_cache.h"
#include "core/tensor.hpp"
#include "device_residency_manager.h"
#include "weights/capacity.h"

namespace sd {
    struct ComputeTask {
        std::string description;
        ggml_cgraph* graph  = nullptr;
        ggml_tensor* output = nullptr;
        std::vector<ggml_tensor*> weights;
        std::map<ggml_tensor*, const void*> inputs;
        std::vector<std::pair<ggml_tensor*, std::string>> debug_tensors;
        int n_threads  = 1;
        bool no_return = false;
        // The caller retries capacity failures with less work, so they are not logged as errors.
        bool capacity_failure_recoverable = false;
        std::function<bool()> read_outputs;
    };

    struct ComputeResult {
        ggml_status status = GGML_STATUS_FAILED;
        Tensor<float> output;
        std::string device_memory_error;
    };

    class ExecutionSession {
        friend class ExecutionEngine;
        friend class GraphExecution;

        ggml_backend_t backend_;
        std::weak_ptr<DeviceResidencyManager> residency_manager_;
        RunnerCache cache_;
        GraphCutTensorCache cut_cache_;
        ComputeWorkspace workspace_;
        std::unordered_set<ggml_tensor*> params_;
        std::vector<ggml_backend_t> extra_backends_;
        size_t max_backend_bytes_ = 0;
        bool layer_split_enabled_ = false;
        std::vector<size_t> backend_limits_;
        ggml_graph_cut::PlanCache plan_cache_;
        std::unordered_map<const ggml_tensor*, ggml_backend_t> weight_assignments_;
        std::unordered_map<const ggml_tensor*, ggml_backend_t> node_assignments_;
        bool primary_notice_logged_ = false;
        std::map<ggml_backend_t, size_t> logged_compute_bytes_;
        size_t logged_segment_count_ = 0;
        bool started_                = false;
        bool executing_              = false;
        bool segmented_compute_      = false;
        bool prefetch_enabled_       = false;
        // Buffers the runner owns across graphs besides its caches (e.g. an LLM KV cache).
        std::function<size_t(ggml_backend_t)> persistent_bytes_;
        // The last graph that ran as one segment, still allocated while the workspace epoch matches.
        ggml_cgraph* replayable_graph_ = nullptr;
        uint64_t replayable_epoch_     = 0;

        size_t resident_bytes(ggml_backend_t backend) const;
        uintptr_t owner_id() const { return reinterpret_cast<uintptr_t>(this); }

    public:
        ExecutionSession(ggml_backend_t backend, const std::shared_ptr<DeviceResidencyManager>& manager);
        ExecutionSession(const ExecutionSession&)            = delete;
        ExecutionSession& operator=(const ExecutionSession&) = delete;

        RunnerCache& cache() { return cache_; }
        bool started() const { return started_; }
        size_t compute_bytes() const { return workspace_.bytes(backend_); }
        void clear_plan_cache() { plan_cache_.graph_cut_plans.clear(); }
        void set_max_backend_bytes(size_t bytes) { max_backend_bytes_ = bytes; }
        void set_layer_split_enabled(bool enabled);
        void set_backend_limits(const std::vector<size_t>& limits);
        void set_runtime_backends(const std::vector<ggml_backend_t>& backends);
        void set_persistent_bytes(std::function<size_t(ggml_backend_t)> bytes) { persistent_bytes_ = std::move(bytes); }
    };

    class ExecutionEngine final : public weights::CapacityProvider {
        friend class GraphExecution;

        std::map<uintptr_t, std::unique_ptr<ExecutionSession>> sessions_;
        DeviceResidencyManager* manager_;

        void sync_residency(ExecutionSession& session);

    public:
        explicit ExecutionEngine(DeviceResidencyManager* manager = nullptr)
            : manager_(manager) {}
        ~ExecutionEngine();
        ExecutionSession& create_session(ggml_backend_t backend, const std::shared_ptr<DeviceResidencyManager>& manager);
        void release_session(ExecutionSession& session);
        bool start(ExecutionSession& session);
        void end(ExecutionSession& session);
        void clear_cache(ExecutionSession& session);
        void discard_graph(ExecutionSession& session);
        void refresh_residency(ExecutionSession& session) { sync_residency(session); }
        // Frees the compute buffer and moves `params` off the compute device between graphs.
        void release_params(ExecutionSession& session, const std::vector<ggml_tensor*>& params);
        // Makes room for `bytes` the runner allocates itself on `backend` (moves other weights off the device).
        bool reserve_runtime_bytes(ExecutionSession& session, ggml_backend_t backend, size_t bytes);
        // Runs `graph` again without rebuilding or reallocating it, when it was the session's last graph,
        // ran as one segment and nothing was allocated since. The caller has written the new inputs.
        bool can_replay(const ExecutionSession& session, ggml_cgraph* graph) const;
        bool replay(ExecutionSession& session, ggml_cgraph* graph, int n_threads);
        bool ensure_capacity(DeviceResidencyManager& manager,
                             const DeviceMemoryRequest& request,
                             const std::vector<ggml_tensor*>& required_params,
                             const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
                             const std::vector<ggml_tensor*>& protected_params,
                             std::string* device_memory_error = nullptr);
        bool reserve(const DeviceMemoryRequest& request,
                     const std::vector<ggml_tensor*>& required_params,
                     const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
                     const std::vector<ggml_tensor*>& protected_params,
                     std::string* device_memory_error) override {
            return manager_ && ensure_capacity(*manager_, request, required_params, preferred_eviction_order, protected_params,
                                               device_memory_error);
        }
        // Graphs, input data and output callbacks remain borrowed until execute returns.
        ComputeResult execute(ExecutionSession& session, const ComputeTask& task);
        // Returns idle buffer pool memory the request needs on each of its devices.
        void trim_buffer_pool(const DeviceResidencyManager& manager,
                              const DeviceMemoryRequest& request,
                              const std::vector<ggml_tensor*>& params) const;
        // Workspace bytes ensure_capacity() can release from other idle sessions on the backend.
        size_t idle_workspace_bytes(uintptr_t owner_id, ggml_backend_t backend) const;
        // Whether ensure_capacity() can make the request fit: reclaimable weights plus idle workspaces.
        bool fits_after_reclaim(const DeviceResidencyManager& manager,
                                const DeviceMemoryRequest& request,
                                const std::vector<ggml_tensor*>& params) const;
    };
}

#endif  // __SD_CORE_EXECUTION_ENGINE_H__
