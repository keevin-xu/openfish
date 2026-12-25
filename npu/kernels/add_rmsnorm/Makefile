# openfish experiment add_rmsnorm_cc: compile the C++ microkernel to add_rmsnorm.o (aircc picks it up from the build dir)
srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
BUILD_DIR ?= build_peano
DIM_N ?= 512
KERNEL_DEFS ?=
AIEOPT_DIR ?= $(if $(MLIR_AIE_INSTALL_DIR),$(subst \,/,$(MLIR_AIE_INSTALL_DIR)),$(shell realpath $(dir $(shell which aie-opt))/..))
WARNING_FLAGS = -Wno-parentheses -Wno-attributes -Wno-macro-redefined -Wno-empty-body
PEANOWRAP2P_FLAGS = -O2 -std=c++20 --target=aie2p-none-unknown-elf ${WARNING_FLAGS} -DNDEBUG -I ${AIEOPT_DIR}/include -D__AIE_API_AIE_ADF_HPP__

compile-kernel:
	mkdir -p $(BUILD_DIR)
	$(PEANO_INSTALL_DIR)/bin/clang++ ${PEANOWRAP2P_FLAGS} -DDIM_N=$(DIM_N) $(KERNEL_DEFS) \
		-c $(srcdir)/add_rmsnorm.cc -o $(BUILD_DIR)/add_rmsnorm.o

# LLVM IR of the microkernel, to compare its ops with the DSL kernel's
emit-ll:
	mkdir -p $(BUILD_DIR)
	$(PEANO_INSTALL_DIR)/bin/clang++ ${PEANOWRAP2P_FLAGS} -DDIM_N=$(DIM_N) $(KERNEL_DEFS) \
		-S -emit-llvm $(srcdir)/add_rmsnorm.cc -o $(BUILD_DIR)/add_rmsnorm.ll
