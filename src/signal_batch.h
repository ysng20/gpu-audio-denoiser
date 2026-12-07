// Copyright 2026 GPU Specialization capstone project.
//
// Reading and writing batches of equal-length float signals.
// File layout: "SIGB", int32 count, int32 length, float32 sample_rate,
// then count * length float32 samples (signal after signal).

#ifndef SRC_SIGNAL_BATCH_H_
#define SRC_SIGNAL_BATCH_H_

#include <string>
#include <vector>

namespace gpudenoise {

struct SignalBatch {
  int count = 0;
  int length = 0;
  float sample_rate = 0.0f;
  std::vector<float> samples;
};

// Loads a batch file. Returns false and fills *error on failure.
bool ReadSignalBatch(const std::string& path, SignalBatch* batch,
                     std::string* error);

// Saves a batch file. Returns false on failure.
bool WriteSignalBatch(const std::string& path, const SignalBatch& batch);

}  // namespace gpudenoise

#endif  // SRC_SIGNAL_BATCH_H_
