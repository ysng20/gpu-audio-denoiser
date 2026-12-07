// Copyright 2026 GPU Specialization capstone project.

#include "denoise_gpu.h"

#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>

#define RETURN_IF_CUDA_ERROR(call)                                 \
  do {                                                             \
    const cudaError_t status_ = (call);                            \
    if (status_ != cudaSuccess) {                                  \
      *error = std::string(#call) + ": " +                         \
               cudaGetErrorString(status_);                        \
      return false;                                                \
    }                                                              \
  } while (0)

#define RETURN_IF_CUFFT_ERROR(call)                                \
  do {                                                             \
    const cufftResult result_ = (call);                            \
    if (result_ != CUFFT_SUCCESS) {                                \
      *error = std::string(#call) + " failed, cuFFT code " +       \
               std::to_string(static_cast<int>(result_));          \
      return false;                                                \
    }                                                              \
  } while (0)

namespace gpudenoise {
namespace {

// One block per signal. Shared-memory tree reduction that computes the mean
// power of the spectrum and the strongest bin (ignoring the DC bin).
__global__ void SpectrumStatsKernel(const cufftComplex* spectrum, int bins,
                                    float* mean_power, int* peak_bin) {
  extern __shared__ unsigned char shared_raw[];
  float* s_sum = reinterpret_cast<float*>(shared_raw);
  float* s_max = s_sum + blockDim.x;
  int* s_idx = reinterpret_cast<int*>(s_max + blockDim.x);

  const cufftComplex* x =
      spectrum + static_cast<size_t>(blockIdx.x) * bins;
  float sum = 0.0f;
  float best = -1.0f;
  int best_idx = 0;
  for (int k = threadIdx.x; k < bins; k += blockDim.x) {
    const float power = x[k].x * x[k].x + x[k].y * x[k].y;
    sum += power;
    if (k > 0 && power > best) {
      best = power;
      best_idx = k;
    }
  }
  s_sum[threadIdx.x] = sum;
  s_max[threadIdx.x] = best;
  s_idx[threadIdx.x] = best_idx;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
      if (s_max[threadIdx.x + stride] > s_max[threadIdx.x]) {
        s_max[threadIdx.x] = s_max[threadIdx.x + stride];
        s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    mean_power[blockIdx.x] = s_sum[0] / bins;
    peak_bin[blockIdx.x] = s_idx[0];
  }
}

// One thread per frequency bin (grid.y = signal). Keeps bins louder than
// factor * mean power, zeroes the rest (noise), and applies the 1/N scale
// needed after the inverse FFT. Counts kept bins with shared + global atomics.
__global__ void SpectralGateKernel(cufftComplex* spectrum, int bins,
                                   const float* mean_power, float factor,
                                   float scale, int* kept_bins) {
  __shared__ int s_kept;
  if (threadIdx.x == 0) s_kept = 0;
  __syncthreads();

  const int signal = blockIdx.y;
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < bins) {
    cufftComplex* x = spectrum + static_cast<size_t>(signal) * bins;
    const float power = x[k].x * x[k].x + x[k].y * x[k].y;
    if (power > factor * mean_power[signal]) {
      x[k].x *= scale;
      x[k].y *= scale;
      atomicAdd(&s_kept, 1);
    } else {
      x[k].x = 0.0f;
      x[k].y = 0.0f;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && s_kept > 0) atomicAdd(&kept_bins[signal], s_kept);
}

// One block per signal: sum((a - b)^2), or sum(a^2) when b is nullptr.
// The result goes to out[signal * 3 + slot].
__global__ void SquaredDifferenceKernel(const float* a, const float* b,
                                        int length, float* out, int slot) {
  extern __shared__ float s_partial[];
  const size_t base = static_cast<size_t>(blockIdx.x) * length;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < length; i += blockDim.x) {
    const float diff = a[base + i] - (b != nullptr ? b[base + i] : 0.0f);
    sum += diff * diff;
  }
  s_partial[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      s_partial[threadIdx.x] += s_partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) out[blockIdx.x * 3 + slot] = s_partial[0];
}

// Device resources for one stream, which handles one chunk of the batch.
struct StreamContext {
  cudaStream_t stream = nullptr;
  cufftHandle forward_plan = 0;
  cufftHandle inverse_plan = 0;
  bool has_forward_plan = false;
  bool has_inverse_plan = false;
  int first = 0;
  int count = 0;
  float* d_noisy = nullptr;
  float* d_clean = nullptr;
  float* d_output = nullptr;
  cufftComplex* d_spectrum = nullptr;
  float* d_mean_power = nullptr;
  int* d_peak_bin = nullptr;
  int* d_kept_bins = nullptr;
  float* d_energy = nullptr;

  ~StreamContext() {
    if (has_forward_plan) cufftDestroy(forward_plan);
    if (has_inverse_plan) cufftDestroy(inverse_plan);
    cudaFree(d_noisy);
    cudaFree(d_clean);
    cudaFree(d_output);
    cudaFree(d_spectrum);
    cudaFree(d_mean_power);
    cudaFree(d_peak_bin);
    cudaFree(d_kept_bins);
    cudaFree(d_energy);
    if (stream != nullptr) cudaStreamDestroy(stream);
  }
};

// Page-locked (pinned) host memory, needed for truly async copies.
template <typename T>
class PinnedBuffer {
 public:
  PinnedBuffer() = default;
  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;
  ~PinnedBuffer() {
    if (data_ != nullptr) cudaFreeHost(data_);
  }
  cudaError_t Allocate(size_t elements) {
    return cudaMallocHost(reinterpret_cast<void**>(&data_),
                          elements * sizeof(T));
  }
  T* get() const { return data_; }

 private:
  T* data_ = nullptr;
};

}  // namespace

bool DenoiseOnGpu(const DenoiseParams& params, int count, int length,
                  const float* noisy, const float* clean, float* denoised,
                  std::vector<SignalStats>* stats, float* elapsed_ms,
                  std::string* error) {
  const int bins = length / 2 + 1;
  const size_t total = static_cast<size_t>(count) * length;
  const bool has_clean = clean != nullptr;

  PinnedBuffer<float> h_noisy, h_clean, h_output, h_energy;
  PinnedBuffer<int> h_peak, h_kept;
  RETURN_IF_CUDA_ERROR(h_noisy.Allocate(total));
  RETURN_IF_CUDA_ERROR(h_output.Allocate(total));
  RETURN_IF_CUDA_ERROR(h_peak.Allocate(count));
  RETURN_IF_CUDA_ERROR(h_kept.Allocate(count));
  RETURN_IF_CUDA_ERROR(h_energy.Allocate(static_cast<size_t>(count) * 3));
  std::memcpy(h_noisy.get(), noisy, total * sizeof(float));
  std::memset(h_energy.get(), 0, static_cast<size_t>(count) * 3 * sizeof(float));
  if (has_clean) {
    RETURN_IF_CUDA_ERROR(h_clean.Allocate(total));
    std::memcpy(h_clean.get(), clean, total * sizeof(float));
  }

  // Split the batch into one chunk per stream and prepare each stream.
  const int num_streams = std::max(1, std::min(params.num_streams, count));
  const int chunk = (count + num_streams - 1) / num_streams;
  std::vector<std::unique_ptr<StreamContext>> contexts;
  for (int s = 0; s < num_streams; ++s) {
    const int first = s * chunk;
    const int n = std::min(chunk, count - first);
    if (n <= 0) break;
    std::unique_ptr<StreamContext> ctx(new StreamContext());
    ctx->first = first;
    ctx->count = n;
    const size_t samples = static_cast<size_t>(n) * length;
    RETURN_IF_CUDA_ERROR(
        cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking));
    RETURN_IF_CUDA_ERROR(cudaMalloc(&ctx->d_noisy, samples * sizeof(float)));
    RETURN_IF_CUDA_ERROR(cudaMalloc(&ctx->d_output, samples * sizeof(float)));
    RETURN_IF_CUDA_ERROR(cudaMalloc(
        &ctx->d_spectrum, static_cast<size_t>(n) * bins * sizeof(cufftComplex)));
    RETURN_IF_CUDA_ERROR(cudaMalloc(&ctx->d_mean_power, n * sizeof(float)));
    RETURN_IF_CUDA_ERROR(cudaMalloc(&ctx->d_peak_bin, n * sizeof(int)));
    RETURN_IF_CUDA_ERROR(cudaMalloc(&ctx->d_kept_bins, n * sizeof(int)));
    RETURN_IF_CUDA_ERROR(cudaMalloc(&ctx->d_energy, 3 * n * sizeof(float)));
    if (has_clean) {
      RETURN_IF_CUDA_ERROR(cudaMalloc(&ctx->d_clean, samples * sizeof(float)));
    }
    int dims[1] = {length};
    RETURN_IF_CUFFT_ERROR(cufftPlanMany(&ctx->forward_plan, 1, dims, nullptr,
                                        1, length, nullptr, 1, bins,
                                        CUFFT_R2C, n));
    ctx->has_forward_plan = true;
    RETURN_IF_CUFFT_ERROR(cufftPlanMany(&ctx->inverse_plan, 1, dims, nullptr,
                                        1, bins, nullptr, 1, length,
                                        CUFFT_C2R, n));
    ctx->has_inverse_plan = true;
    RETURN_IF_CUFFT_ERROR(cufftSetStream(ctx->forward_plan, ctx->stream));
    RETURN_IF_CUFFT_ERROR(cufftSetStream(ctx->inverse_plan, ctx->stream));
    contexts.push_back(std::move(ctx));
  }

  // Queue all work. Each stream runs copy -> FFT -> kernels -> IFFT -> copy
  // independently, so copies of one chunk overlap compute of another.
  RETURN_IF_CUDA_ERROR(cudaDeviceSynchronize());
  const auto start = std::chrono::steady_clock::now();
  const int block = params.block_size;
  const size_t stats_shared = block * (2 * sizeof(float) + sizeof(int));
  const size_t energy_shared = block * sizeof(float);
  const float scale = 1.0f / static_cast<float>(length);

  for (auto& ctx : contexts) {
    const size_t offset = static_cast<size_t>(ctx->first) * length;
    const size_t bytes = static_cast<size_t>(ctx->count) * length * sizeof(float);
    cudaStream_t st = ctx->stream;

    RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(ctx->d_noisy, h_noisy.get() + offset,
                                         bytes, cudaMemcpyHostToDevice, st));
    RETURN_IF_CUDA_ERROR(
        cudaMemsetAsync(ctx->d_kept_bins, 0, ctx->count * sizeof(int), st));
    if (has_clean) {
      RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(ctx->d_clean,
                                           h_clean.get() + offset, bytes,
                                           cudaMemcpyHostToDevice, st));
      SquaredDifferenceKernel<<<ctx->count, block, energy_shared, st>>>(
          ctx->d_clean, nullptr, length, ctx->d_energy, 0);
      SquaredDifferenceKernel<<<ctx->count, block, energy_shared, st>>>(
          ctx->d_noisy, ctx->d_clean, length, ctx->d_energy, 1);
    }

    RETURN_IF_CUFFT_ERROR(
        cufftExecR2C(ctx->forward_plan, ctx->d_noisy, ctx->d_spectrum));
    SpectrumStatsKernel<<<ctx->count, block, stats_shared, st>>>(
        ctx->d_spectrum, bins, ctx->d_mean_power, ctx->d_peak_bin);
    const dim3 gate_grid((bins + block - 1) / block, ctx->count);
    SpectralGateKernel<<<gate_grid, block, 0, st>>>(
        ctx->d_spectrum, bins, ctx->d_mean_power, params.threshold_factor,
        scale, ctx->d_kept_bins);
    RETURN_IF_CUFFT_ERROR(
        cufftExecC2R(ctx->inverse_plan, ctx->d_spectrum, ctx->d_output));
    if (has_clean) {
      SquaredDifferenceKernel<<<ctx->count, block, energy_shared, st>>>(
          ctx->d_output, ctx->d_clean, length, ctx->d_energy, 2);
    }
    RETURN_IF_CUDA_ERROR(cudaGetLastError());

    RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(h_output.get() + offset,
                                         ctx->d_output, bytes,
                                         cudaMemcpyDeviceToHost, st));
    RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(h_peak.get() + ctx->first,
                                         ctx->d_peak_bin,
                                         ctx->count * sizeof(int),
                                         cudaMemcpyDeviceToHost, st));
    RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(h_kept.get() + ctx->first,
                                         ctx->d_kept_bins,
                                         ctx->count * sizeof(int),
                                         cudaMemcpyDeviceToHost, st));
    if (has_clean) {
      RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
          h_energy.get() + 3 * static_cast<size_t>(ctx->first),
          ctx->d_energy, 3 * ctx->count * sizeof(float),
          cudaMemcpyDeviceToHost, st));
    }
  }
  RETURN_IF_CUDA_ERROR(cudaDeviceSynchronize());
  *elapsed_ms = static_cast<float>(
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - start)
          .count());

  std::memcpy(denoised, h_output.get(), total * sizeof(float));
  stats->assign(count, SignalStats());
  for (int i = 0; i < count; ++i) {
    SignalStats& s = (*stats)[i];
    s.dominant_bin = h_peak.get()[i];
    s.kept_bins = h_kept.get()[i];
    s.clean_energy = h_energy.get()[3 * i];
    s.noisy_error_energy = h_energy.get()[3 * i + 1];
    s.denoised_error_energy = h_energy.get()[3 * i + 2];
  }
  return true;
}

}  // namespace gpudenoise
