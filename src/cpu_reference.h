// Copyright 2026 GPU Specialization capstone project.
//
// Plain CPU version of the GPU denoiser, used to verify the GPU results and
// to measure the GPU speedup.

#ifndef SRC_CPU_REFERENCE_H_
#define SRC_CPU_REFERENCE_H_

namespace gpudenoise {

// Denoises one signal with the same spectral-gating rule as the GPU code.
// length must be a power of two (radix-2 FFT).
void CpuDenoiseSignal(const float* noisy, int length, float threshold_factor,
                      float* denoised, int* dominant_bin);

}  // namespace gpudenoise

#endif  // SRC_CPU_REFERENCE_H_
