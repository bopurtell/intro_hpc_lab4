# Lab 4 (Jacobi). Run `make` on a GPU node after `module load cuda` and your MPI module.
NVCC   ?= nvcc
ARCH   ?= sm_89           # NVIDIA L4 (Ada). Override for another GPU, e.g. ARCH=sm_80 for an A100.
NVFLAGS = -O2 -std=c++17 -arch=$(ARCH) -lineinfo

all: jacobi_single jacobi_mpi

jacobi_single: jacobi_single.cu jacobi_common.cuh
	$(NVCC) $(NVFLAGS) $< -o $@

# nvcc uses the MPI compiler wrapper as its host compiler so the MPI headers and libraries are found.
jacobi_mpi: jacobi_mpi.cu jacobi_common.cuh
	$(NVCC) $(NVFLAGS) -ccbin mpicxx $< -o $@

# Optional: pass device pointers straight to MPI (needs a CUDA-aware MPI build).
cuda_aware: jacobi_mpi.cu jacobi_common.cuh
	$(NVCC) $(NVFLAGS) -DCUDA_AWARE_MPI=1 -ccbin mpicxx $< -o jacobi_mpi

# NCCL extension. Needs the NCCL library. If nccl.h is not on the default path, set NCCL_HOME.
NCCL_HOME ?=
NCCL_FLAGS = $(if $(NCCL_HOME),-I$(NCCL_HOME)/include -L$(NCCL_HOME)/lib) -lnccl

nccl: jacobi_nccl

jacobi_nccl: jacobi_nccl.cu jacobi_common.cuh
	$(NVCC) $(NVFLAGS) -ccbin mpicxx $< $(NCCL_FLAGS) -o $@

clean:
	rm -f jacobi_single jacobi_mpi jacobi_nccl
