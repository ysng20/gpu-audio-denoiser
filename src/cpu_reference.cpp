// Copyright 2026 GPU Specialization capstone project.

#include "cpu_reference.h"

#include <cmath>
#include <complex>
#include <utility>
#include <vector>

namespace gpudenoise {
namespace {

const double kPi = 3.14159265358979323846;

// In-place iterative radix-2 Cooley-Tukey FFT.
void Fft(std::vector<std::complex<double>>* data, bool inverse) {
  std::vector<std::complex<double>>& a = *data;
  const int n = static_cast<int>(a.size());
  for (int i = 1, j = 0; i < n; ++i) {
    int bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(a[i], a[j]);
  }
  for (int len = 2; len <= n; len <<= 1) {
    const double angle = 2.0 * kPi / len * (inverse ? 1.0 : -1.0);
    const std::complex<double> step(std::cos(angle), std::sin(angle));
    for (int start = 0; start < n; start += len) {
      std::complex<double> w(1.0, 0.0);
      for (int k = 0; k < len / 2; ++k) {
        const std::complex<double> u = a[start + k];
        const std::complex<double> v = a[start + k + len / 2] * w;
        a[start + k] = u + v;
        a[start + k + len / 2] = u - v;
        w *= step;
      }
    }
  }
}

}  // namespace

void CpuDenoiseSignal(const float* noisy, int length, float threshold_factor,
                      float* denoised, int* dominant_bin) {
  std::vector<std::complex<double>> spectrum(length);
  for (int i = 0; i < length; ++i) spectrum[i] = noisy[i];
  Fft(&spectrum, false);

  const int bins = length / 2 + 1;
  double total_power = 0.0;
  double best_power = -1.0;
  int best_bin = 0;
  for (int k = 0; k < bins; ++k) {
    const double power = std::norm(spectrum[k]);
    total_power += power;
    if (k > 0 && power > best_power) {
      best_power = power;
      best_bin = k;
    }
  }
  const double threshold = threshold_factor * (total_power / bins);
  for (int k = 0; k < bins; ++k) {
    if (std::norm(spectrum[k]) <= threshold) {
      spectrum[k] = 0.0;
      if (k > 0 && k < length - k) spectrum[length - k] = 0.0;
    }
  }
  Fft(&spectrum, true);
  for (int i = 0; i < length; ++i) {
    denoised[i] = static_cast<float>(spectrum[i].real() / length);
  }
  *dominant_bin = best_bin;
}

}  // namespace gpudenoise
