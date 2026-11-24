#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cmath>
#include <limits>
#include <optional>
#include <type_traits>

namespace {

constexpr int warp_size = 32;
constexpr int max_widths = 8;
constexpr unsigned warp_mask = 0xffffffffu;

struct Widths {
    double values[max_widths];
    int size;
};

struct NodeIds {
    const int32_t* narrow;
    const int64_t* wide;

    __device__ int64_t operator[](int64_t index) const {
        return wide ? wide[index] : narrow[index];
    }
};

NodeIds node_ids(const torch::Tensor& tensor) {
    if (tensor.scalar_type() == torch::kInt64) return {nullptr, tensor.data_ptr<int64_t>()};
    return {tensor.data_ptr<int32_t>(), nullptr};
}

template <typename Row, typename Time>
__device__ int64_t lower_bound(const Row* rows, const Time* times, int64_t num_events,
                               int64_t lo, int64_t hi, double cutoff) {
    while (lo < hi) {
        int64_t mid = lo + (hi - lo) / 2;
        int64_t event = rows[mid];
        if (event >= 0 && event < num_events && static_cast<double>(times[event]) < cutoff) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

template <typename Offset, typename Row, typename Time>
__global__ void window_aggregates_kernel(
    const Offset* offsets, const Row* rows, NodeIds src, NodeIds dst, const Time* timestamps,
    const Offset* counts, NodeIds nodes, const double* cutoffs, NodeIds partners,
    int64_t* out_counts, double* out_age, int64_t* out_partners, int64_t num_nodes,
    int64_t num_rows, int64_t num_events, int64_t batch_size, Widths widths
) {
    int64_t query = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / warp_size;
    if (query >= batch_size) return;
    int lane = threadIdx.x % warp_size;

    int64_t node = nodes[query];
    double cutoff = cutoffs[query];
    long long start = 0;
    long long upper = 0;
    double age = 0.0;
    if (lane == 0 && node >= 0 && node < num_nodes) {
        start = offsets[node];
        if (start >= 0 && start <= num_rows) {
            int64_t end = offsets[node + 1];
            if (counts) {
                int64_t count = counts[node];
                end = count >= 0 && count <= num_rows - start ? start + count : start;
            }
            if (end >= start && end <= num_rows) {
                upper = lower_bound(rows, timestamps, num_events, start, end, cutoff);
                if (upper > start) {
                    int64_t latest = rows[upper - 1];
                    if (latest >= 0 && latest < num_events) age = cutoff - timestamps[latest];
                }
            } else {
                upper = start;
            }
        } else {
            start = 0;
        }
    }
    start = __shfl_sync(warp_mask, start, 0);
    upper = __shfl_sync(warp_mask, upper, 0);
    age = __shfl_sync(warp_mask, age, 0);

    long long lower = upper;
    if (lane < widths.size) {
        lower = lower_bound(rows, timestamps, num_events, start, upper, cutoff - widths.values[lane]);
        int64_t output = query * widths.size + lane;
        out_counts[output] = upper - lower;
        out_age[output] = lower < upper ? age : 0.0;
    }

    if (out_partners) {
        int64_t target = partners[query];
        long long lower_bounds[max_widths];
        long long first = upper;
        #pragma unroll
        for (int i = 0; i < max_widths; ++i) {
            lower_bounds[i] = __shfl_sync(warp_mask, lower, i);
            first = lower_bounds[i] < first ? lower_bounds[i] : first;
        }

        long long matches[max_widths] = {};
        if (target >= 0 && target < num_nodes) {
            for (int64_t pos = first + lane; pos < upper; pos += warp_size) {
                int64_t event = rows[pos];
                if (event < 0 || event >= num_events) continue;
                int64_t other = src[event] == node ? dst[event] : src[event];
                if (other == target) {
                    #pragma unroll
                    for (int i = 0; i < max_widths; ++i) matches[i] += pos >= lower_bounds[i];
                }
            }
        }

        #pragma unroll
        for (int i = 0; i < max_widths; ++i) {
            if (i < widths.size) {
                auto count = matches[i];
                #pragma unroll
                for (int distance = warp_size / 2; distance > 0; distance /= 2) {
                    count += __shfl_down_sync(warp_mask, count, distance);
                }
                if (lane == 0) out_partners[query * widths.size + i] = count;
            }
        }
    }
}

void check_vector(const torch::Tensor& tensor, const torch::Device& device, const char* name) {
    TORCH_CHECK(tensor.device() == device && tensor.dim() == 1 && tensor.is_contiguous(),
                name, " must be a contiguous vector on ", device);
}

void check_ids(const torch::Tensor& tensor, const torch::Device& device, const char* name) {
    check_vector(tensor, device, name);
    TORCH_CHECK(tensor.scalar_type() == torch::kInt32 || tensor.scalar_type() == torch::kInt64,
                name, " must have dtype int32 or int64");
}

}  // namespace

std::vector<torch::Tensor> indexed_window_aggregates_cuda(
    const torch::Tensor& offsets, const torch::Tensor& rows, const torch::Tensor& src,
    const torch::Tensor& dst, const torch::Tensor& timestamps, const std::optional<torch::Tensor>& counts,
    const torch::Tensor& nodes, const torch::Tensor& cutoffs, const std::optional<torch::Tensor>& partners,
    const std::vector<double>& window_widths
) {
    const auto device = nodes.device();
    TORCH_CHECK(device.is_cuda(), "indexed_window_aggregates requires CUDA tensors");
    check_ids(offsets, device, "offsets");
    check_ids(rows, device, "rows");
    check_ids(src, device, "src");
    check_ids(dst, device, "dst");
    check_ids(nodes, device, "nodes");
    check_vector(timestamps, device, "timestamps");
    check_vector(cutoffs, device, "cutoffs");
    TORCH_CHECK(timestamps.scalar_type() == torch::kFloat64 || timestamps.scalar_type() == torch::kFloat32,
                "timestamps must have dtype float32 or float64");
    TORCH_CHECK(cutoffs.scalar_type() == torch::kFloat64, "cutoffs must have dtype float64");
    TORCH_CHECK(offsets.numel() > 0, "offsets must contain a terminal entry");
    TORCH_CHECK(src.numel() == dst.numel() && src.numel() == timestamps.numel(), "event columns must match");
    TORCH_CHECK(nodes.numel() == cutoffs.numel(), "nodes and cutoffs must match");
    int64_t num_nodes = offsets.numel() - 1;
    if (counts) {
        check_vector(*counts, device, "counts");
        TORCH_CHECK(counts->scalar_type() == offsets.scalar_type() && counts->numel() == num_nodes,
                    "counts must match the offsets dtype and contain one entry per node");
    }
    if (partners) {
        check_ids(*partners, device, "partners");
        TORCH_CHECK(partners->numel() == nodes.numel(), "partners and nodes must match");
    }
    TORCH_CHECK(!window_widths.empty() && window_widths.size() <= max_widths, "expected 1 to 8 window widths");
    Widths widths{};
    widths.size = static_cast<int>(window_widths.size());
    for (int i = 0; i < widths.size; ++i) {
        TORCH_CHECK(std::isfinite(window_widths[i]) && window_widths[i] >= 0,
                    "window widths must be finite nonnegative numbers");
        widths.values[i] = window_widths[i];
    }

    const c10::cuda::CUDAGuard device_guard(device);
    int64_t batch_size = nodes.numel();
    auto out_counts = torch::empty({batch_size, widths.size}, nodes.options().dtype(torch::kInt64));
    auto out_age = torch::empty({batch_size, widths.size}, cutoffs.options());
    auto out_partners = partners ? torch::empty_like(out_counts) : torch::Tensor();
    if (batch_size) {
        constexpr int threads = 128;
        constexpr int queries_per_block = threads / warp_size;
        int64_t blocks = (batch_size - 1) / queries_per_block + 1;
        TORCH_CHECK(blocks <= std::numeric_limits<int>::max(), "too many window queries for a CUDA launch");
        auto stream = at::cuda::getCurrentCUDAStream(nodes.get_device());
        auto launch = [&](auto* offset_ptr, auto* row_ptr, auto* time_ptr) {
            using Offset = std::remove_cv_t<std::remove_pointer_t<decltype(offset_ptr)>>;
            window_aggregates_kernel<<<blocks, threads, 0, stream>>>(
                offset_ptr, row_ptr, node_ids(src), node_ids(dst), time_ptr,
                counts ? counts->data_ptr<Offset>() : nullptr, node_ids(nodes), cutoffs.data_ptr<double>(),
                partners ? node_ids(*partners) : NodeIds{}, out_counts.data_ptr<int64_t>(), out_age.data_ptr<double>(),
                partners ? out_partners.data_ptr<int64_t>() : nullptr, num_nodes, rows.numel(), timestamps.numel(),
                batch_size, widths
            );
        };
        auto dispatch_time = [&](auto* offset_ptr, auto* row_ptr) {
            if (timestamps.scalar_type() == torch::kFloat64) launch(offset_ptr, row_ptr, timestamps.data_ptr<double>());
            else launch(offset_ptr, row_ptr, timestamps.data_ptr<float>());
        };
        auto dispatch_rows = [&](auto* offset_ptr) {
            if (rows.scalar_type() == torch::kInt64) dispatch_time(offset_ptr, rows.data_ptr<int64_t>());
            else dispatch_time(offset_ptr, rows.data_ptr<int32_t>());
        };
        if (offsets.scalar_type() == torch::kInt64) dispatch_rows(offsets.data_ptr<int64_t>());
        else dispatch_rows(offsets.data_ptr<int32_t>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (partners) return {out_counts, out_age, out_partners};
    return {out_counts, out_age};
}
