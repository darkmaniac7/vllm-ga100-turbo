# vllm-ga100-turbo build pipeline (SM80 SASS -> Rust runtime -> CUDA decode kernels -> PyTorch extension)
NVCC      ?= /usr/local/cuda/bin/nvcc
NVDISASM  ?= /usr/local/cuda/bin/nvdisasm
NASM      ?= nasm
CARGO     ?= cargo
PYTHON    ?= python3
CXX       ?= g++
CXXSTD    ?= c++17
CUDA_HOME ?= /usr/local/cuda

BUILD     := build
SITE      := $(BUILD)/site/vllm_ga100_turbo
CU_SRCS   := csrc/ga100_bf16_gemv.cu csrc/ga100_marlin_moe_decode.cu csrc/ga100_q8_gemv.cu csrc/ga100_v4_decode.cu csrc/ga100_p2p_ring_ar.cu csrc/ga100_dsa_indexer.cu csrc/ga100_dsa_prefill_mqa.cu csrc/ga100_dsa_decode_v6.cu
CU_OBJS   := $(patsubst csrc/%.cu,$(BUILD)/%.o,$(CU_SRCS))

.PHONY: all sass rust cuda ext-local ext-docker site clean verify-sass

all: sass rust cuda ext-local site

$(BUILD) $(SITE):
	mkdir -p $@

$(BUILD)/skel_sm80.cubin: sass/skel_sm80.cu | $(BUILD)
	$(NVCC) -cubin -arch=sm_80 $< -o $@

$(BUILD)/ga100_turbo_allreduce.o: sass/ga100_turbo_allreduce.asm sass/sass_sm80.inc sass/sass_ext_sm80.inc | $(BUILD)
	$(NASM) -f elf64 -I sass/ $< -o $@

$(BUILD)/ga100_turbo_sm80.cubin: $(BUILD)/skel_sm80.cubin $(BUILD)/ga100_turbo_allreduce.o sass/kernels_spec.json tools/pack_sm80_cubin.py
	$(PYTHON) tools/pack_sm80_cubin.py \
		--skel $(BUILD)/skel_sm80.cubin \
		--nasm-obj $(BUILD)/ga100_turbo_allreduce.o \
		--spec sass/kernels_spec.json \
		--out $@ \
		--verify --nvdisasm $(NVDISASM)

sass: $(BUILD)/ga100_turbo_sm80.cubin

verify-sass: sass
	$(PYTHON) tools/sass_toolchain/test_toolchain.py

$(BUILD)/libga100_turbo_rt.so: $(BUILD)/ga100_turbo_sm80.cubin rust/ga100_turbo_rt/Cargo.toml $(wildcard rust/ga100_turbo_rt/src/*.rs)
	$(CARGO) build --release --manifest-path rust/ga100_turbo_rt/Cargo.toml
	cp -f rust/ga100_turbo_rt/target/release/libga100_turbo_rt.so $@

rust: $(BUILD)/libga100_turbo_rt.so

$(BUILD)/ga100_dsa_indexer.o: csrc/ga100_dsa_indexer.cu | $(BUILD)
	$(NVCC) -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC -c $< -o $@

$(BUILD)/ga100_dsa_prefill_mqa.o: csrc/ga100_dsa_prefill_mqa.cu | $(BUILD)
	$(NVCC) -O3 -std=c++17 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_120,code=sm_120 -Xcompiler -fPIC -c $< -o $@

$(BUILD)/ga100_dsa_decode_v6.o: csrc/ga100_dsa_decode_v6.cu | $(BUILD)
	$(NVCC) -O3 -std=c++17 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_120,code=sm_120 -Xcompiler -fPIC -c $< -o $@

$(BUILD)/%.o: csrc/%.cu | $(BUILD)
	$(NVCC) -O3 --use_fast_math -arch=sm_80 -Xcompiler -fPIC -c $< -o $@

cuda: $(CU_OBJS)

ext-local: $(BUILD)/libga100_turbo_rt.so $(CU_OBJS) csrc/ga100_turbo_ops.cpp | $(SITE)
	@PYINC=$$($(PYTHON) -c 'import sysconfig; print(sysconfig.get_path("include"))'); \
	TDIR=$$($(PYTHON) -c 'import torch, os; print(os.path.dirname(torch.__file__))'); \
	EXT=$$($(PYTHON) -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))'); \
	$(CXX) -O3 -std=$(CXXSTD) -w -shared -fPIC \
		-DTORCH_EXTENSION_NAME=_C_ga100_turbo -DTORCH_API_INCLUDE_EXTENSION_H \
		-I"$$PYINC" -I"$$TDIR/include" -I"$$TDIR/include/torch/csrc/api/include" -I"$(CUDA_HOME)/include" \
		csrc/ga100_turbo_ops.cpp $(CU_OBJS) \
		-L"$$TDIR/lib" -L"$(BUILD)" -L"$(CUDA_HOME)/lib64" \
		-Wl,-rpath,'$$ORIGIN' -lga100_turbo_rt -ltorch -ltorch_cpu -ltorch_cuda -ltorch_python -lc10 -lc10_cuda -lcudart \
		-o "$(SITE)/_C_ga100_turbo$$EXT" && \
	echo "Built $(SITE)/_C_ga100_turbo$$EXT"

ext-docker: $(BUILD)/libga100_turbo_rt.so $(CU_OBJS) csrc/ga100_turbo_ops.cpp | $(SITE)
	bash tools/build_ext.sh

site: $(BUILD)/libga100_turbo_rt.so | $(SITE)
	cp -f $(BUILD)/libga100_turbo_rt.so $(SITE)/
	cp -f vllm_ga100_turbo/*.py $(SITE)/

clean:
	rm -rf $(BUILD) rust/ga100_turbo_rt/target vllm_ga100_turbo.egg-info
