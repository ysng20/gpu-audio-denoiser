# Build file for gpu_denoise. Recipe lines start with '>' instead of a tab.
.RECIPEPREFIX := >

NVCC ?= nvcc
NVCC_FLAGS := -O2 --std c++17 -Wno-deprecated-gpu-targets
LIBS := -lcufft
SRC_DIR := src
BIN_DIR := bin
TARGET := $(BIN_DIR)/gpu_denoise
SRCS := $(wildcard $(SRC_DIR)/*.cu) $(wildcard $(SRC_DIR)/*.cpp)
HDRS := $(wildcard $(SRC_DIR)/*.h)

.PHONY: all build data run clean

all: build

build: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
> @mkdir -p $(BIN_DIR)
> $(NVCC) $(NVCC_FLAGS) -I$(SRC_DIR) $(SRCS) -o $@ $(LIBS)

data:
> python3 scripts/make_signals.py

run: build
> ./run.sh

clean:
> rm -rf $(BIN_DIR)
