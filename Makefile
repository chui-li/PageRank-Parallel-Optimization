CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -fopenmp
NVCC     ?= nvcc
ARCH     ?= sm_89            # RTX 4090 (Ada). Change if your GPU differs.
NVFLAGS  ?= -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -fopenmp
BIN      := build
TOOLS    := graphconv graphexport graphreorder graphstat pr_serial pr_omp rankcmp kernel_emul
HAVE_NVCC := $(shell command -v $(NVCC) 2>/dev/null)

all: $(addprefix $(BIN)/,$(TOOLS)) $(if $(HAVE_NVCC),$(BIN)/pr_gpu)
	@$(if $(HAVE_NVCC),,echo "note: nvcc not found, skipped build/pr_gpu (CPU tools built)")

$(BIN)/%.o: src/%.cpp src/graph.hpp src/stats.hpp src/hybrid.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BIN)/graphconv: $(BIN)/graphconv.o $(BIN)/graph.o
	$(CXX) $(CXXFLAGS) $^ -o $@
$(BIN)/graphexport: $(BIN)/graphexport.o $(BIN)/graph.o
	$(CXX) $(CXXFLAGS) $^ -o $@
$(BIN)/graphreorder: $(BIN)/graphreorder.o $(BIN)/graph.o
	$(CXX) $(CXXFLAGS) $^ -o $@
$(BIN)/graphstat: $(BIN)/graphstat.o $(BIN)/graph.o $(BIN)/stats.o
	$(CXX) $(CXXFLAGS) $^ -o $@
$(BIN)/pr_serial: $(BIN)/pr_serial.o $(BIN)/graph.o
	$(CXX) $(CXXFLAGS) $^ -o $@
$(BIN)/pr_omp: $(BIN)/pr_omp.o $(BIN)/graph.o
	$(CXX) $(CXXFLAGS) $^ -o $@
$(BIN)/rankcmp: $(BIN)/rankcmp.o
	$(CXX) $(CXXFLAGS) $^ -o $@
# host-side emulation of the GPU work mappings (runs without a GPU)
$(BIN)/kernel_emul: tests/kernel_emul.cpp src/gpu/mapping.hpp src/hybrid.cpp src/graph.cpp src/hybrid.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) tests/kernel_emul.cpp src/hybrid.cpp src/graph.cpp -o $@
# GPU program (needs nvcc and a CUDA GPU)
$(BIN)/pr_gpu: src/gpu/pr_gpu.cu src/gpu/mapping.hpp src/hybrid.cpp src/hybrid.hpp src/graph.cpp src/graph.hpp | $(BIN)
	$(NVCC) $(NVFLAGS) src/gpu/pr_gpu.cu src/hybrid.cpp src/graph.cpp -o $@

$(BIN):
	mkdir -p $(BIN)

test: all
	bash tests/run_tests.sh

clean:
	rm -rf $(BIN) tests/tmp

.PHONY: all test clean
