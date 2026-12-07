// Copyright 2026 GPU Specialization capstone project.
//
// GPU batch denoiser: batched cuFFT, custom CUDA kernels for spectral gating
// and statistics, and several CUDA streams to overlap copies with compute.

#ifndef SRC_DENOISE_GPU_H_
#define SRC_DENOISE_GPU_H_

#include <string>
#include <vector>

namespace gpudenoise {

struct DenoiseParams {
  float threshold_factor = 8.0f;  // keep bins with power > factor * mean
  int num_streams = 4;            // CUDA streams the batch is split over
  int block_size = 256;           // threads per block (power of two)
};

struct SignalStats {
  float clean_energy = 0.0f;           // sum(clean^2)
  float noisy_error_energy = 0.0f;     // sum((noisy - clean)^2)
  float denoised_error_energy = 0.0f;  // sum((denoised - clean)^2)
  int dominant_bin = 0;                // strongest frequency bin
  int kept_bins = 0;                   // bins that passed the gate
};

// Denoises count signals of length samples each. clean may be nullptr, in
// which case the energy fields stay 0. elapsed_ms receives the GPU pipeline
// time (host-to-device copy, FFTs, kernels, device-to-host copy).
bool DenoiseOnGpu(const DenoiseParams& params, int count, int length,
                  const float* noisy, const float* clean, float* denoised,
                  std::vector<SignalStats>* stats, float* elapsed_ms,
                  std::string* error);

}  // namespace gpudenoise

#endif  // SRC_DENOISE_GPU_H_
