// Copyright 2026 GPU Specialization capstone project.

#include "signal_batch.h"

#include <cstdint>
#include <cstring>
#include <fstream>

namespace gpudenoise {
namespace {

const char kMagic[4] = {'S', 'I', 'G', 'B'};

}  // namespace

bool ReadSignalBatch(const std::string& path, SignalBatch* batch,
                     std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *error = "cannot open " + path;
    return false;
  }
  char magic[4];
  int32_t count = 0;
  int32_t length = 0;
  float sample_rate = 0.0f;
  in.read(magic, 4);
  in.read(reinterpret_cast<char*>(&count), sizeof(count));
  in.read(reinterpret_cast<char*>(&length), sizeof(length));
  in.read(reinterpret_cast<char*>(&sample_rate), sizeof(sample_rate));
  if (!in || std::memcmp(magic, kMagic, 4) != 0) {
    *error = path + " is not a signal batch file";
    return false;
  }
  if (count <= 0 || length < 16 || sample_rate <= 0.0f) {
    *error = "invalid header in " + path;
    return false;
  }
  batch->count = count;
  batch->length = length;
  batch->sample_rate = sample_rate;
  batch->samples.resize(static_cast<size_t>(count) * length);
  const std::streamsize bytes =
      static_cast<std::streamsize>(batch->samples.size() * sizeof(float));
  in.read(reinterpret_cast<char*>(batch->samples.data()), bytes);
  if (in.gcount() != bytes) {
    *error = path + " is truncated";
    return false;
  }
  return true;
}

bool WriteSignalBatch(const std::string& path, const SignalBatch& batch) {
  std::ofstream out(path, std::ios::binary);
  if (!out) return false;
  const int32_t count = batch.count;
  const int32_t length = batch.length;
  out.write(kMagic, 4);
  out.write(reinterpret_cast<const char*>(&count), sizeof(count));
  out.write(reinterpret_cast<const char*>(&length), sizeof(length));
  out.write(reinterpret_cast<const char*>(&batch.sample_rate),
            sizeof(batch.sample_rate));
  out.write(reinterpret_cast<const char*>(batch.samples.data()),
            static_cast<std::streamsize>(batch.samples.size() *
                                         sizeof(float)));
  return out.good();
}

}  // namespace gpudenoise
