// University of Florida
// Author: Bohdan Purtell
// Course: EEL4930, Intro to HPC / GPU Computing, Lab 4
// Module: "jacobi_nccl.cu"
// Two-GPU Jacobi with the halo exchange and residual done by NCCL in a CUDA stream
// (extra credit). original handout header below
//
// jacobi_nccl.cu  (Lab 4, Jacobi version, NCCL extension)  STUDENT STARTER
//
// The same Jacobi solver on several GPUs, with the same checks. The difference is how the GPUs
// talk. Here the halo exchange and the residual reduction are NCCL operations that are ENQUEUED in a
// CUDA stream, in order after the kernel. The host does not wait for the kernel before the exchange.
// MPI is used only to start the processes and to hand out one NCCL unique id.
//
// Everything is written for you (the same row split, neighbors, and buffers as jacobi_mpi.cu)
// except three short pieces marked  TODO N1  to  TODO N3. Search for "TODO".
//
// Usage: mpirun -np 2 ./jacobi_nccl [NY NX ITERS]    (default 4096 4096 2000)
#include <mpi.h>
#include <nccl.h>

#include <cstring>
#include <utility>

#include "jacobi_common.cuh"

#define NCCL_CHECK(call)                                                         \
  do {                                                                           \
    ncclResult_t res_ = (call);                                                  \
    if (res_ != ncclSuccess) {                                                   \
      fprintf(stderr, "NCCL error: %s (%s:%d)\n", ncclGetErrorString(res_),      \
              __FILE__, __LINE__);                                               \
      exit(1);                                                                   \
    }                                                                            \
  } while (0)

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  int NY = (argc > 1) ? atoi(argv[1]) : 4096;
  int NX = (argc > 2) ? atoi(argv[2]) : 4096;
  int iters = (argc > 3) ? atoi(argv[3]) : 2000;
  if (NY < 4 * size || NX < 3 || iters < 1) {
    if (rank == 0) fprintf(stderr, "usage: %s NY NX ITERS  (NY >= 4 * ranks)\n", argv[0]);
    MPI_Finalize();
    return 1;
  }

  // ---- provided: one GPU per rank, rows split, neighbors (as in jacobi_mpi.cu) -------
  MPI_Comm node;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
  int local_rank = 0, ndev = 1;
  MPI_Comm_rank(node, &local_rank);
  CUDA_CHECK(cudaGetDeviceCount(&ndev));
  CUDA_CHECK(cudaSetDevice(local_rank % ndev));   // NCCL needs a different GPU for every rank

  int base = NY / size, rem = NY % size;
  int my_rows = base + (rank < rem ? 1 : 0);
  int first_row = rank * base + (rank < rem ? rank : rem);
  int ny_local = my_rows + 2;
  int y_begin = (rank == 0) ? 2 : 1;
  int y_end = (rank == size - 1) ? ny_local - 3 : ny_local - 2;
  // NCCL has no MPI_PROC_NULL. A missing neighbor is -1 here, and you must skip its calls.
  int up = (rank == 0) ? -1 : rank - 1;
  int down = (rank == size - 1) ? -1 : rank + 1;
  printf("rank %d of %d: local_rank %d, owns global rows %d to %d (%d rows)\n", rank, size,
         local_rank, first_row, first_row + my_rows - 1, my_rows);

  // ---- provided: allocate, initialize, and make the stream everything runs in ----------
  std::vector<float> h;
  init_local(h, NY, NX, first_row, my_rows);
  size_t bytes = (size_t)ny_local * NX * sizeof(float);
  float *d_old, *d_new;
  double* d_res;
  CUDA_CHECK(cudaMalloc(&d_old, bytes));
  CUDA_CHECK(cudaMalloc(&d_new, bytes));
  CUDA_CHECK(cudaMalloc(&d_res, sizeof(double)));
  CUDA_CHECK(cudaMemcpy(d_old, h.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_new, h.data(), bytes, cudaMemcpyHostToDevice));
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));

  // =========================================================================
  // TODO N1  Create the NCCL communicator.
  //   1. Rank 0 creates a unique id:      ncclGetUniqueId(&id)
  //   2. Every rank receives it from rank 0 with MPI_Bcast (sizeof(id) bytes, MPI_BYTE).
  //   3. Every rank joins:                ncclCommInitRank(&comm, size, id, rank)
  // Wrap each NCCL call in NCCL_CHECK(...).
  // =========================================================================
  ncclUniqueId id;
  std::memset(&id, 0, sizeof(id));
  ncclComm_t comm = nullptr;
  if (rank == 0) NCCL_CHECK(ncclGetUniqueId(&id));
  MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
  NCCL_CHECK(ncclCommInitRank(&comm, size, id, rank));

  double residual = 0.0;
  CUDA_CHECK(cudaDeviceSynchronize());
  MPI_Barrier(MPI_COMM_WORLD);
  double t0 = MPI_Wtime();

  for (int it = 0; it < iters; ++it) {
    // ---- provided: compute the new grid, in the stream ---------------------
    CUDA_CHECK(cudaMemsetAsync(d_res, 0, sizeof(double), stream));
    launch_jacobi_step(d_old, d_new, NX, y_begin, y_end, d_res, stream);

    // ---- provided: the four row pointers in the new array ------------------
    float* top_owned = d_new + NX;
    float* bottom_owned = d_new + (size_t)(ny_local - 2) * NX;
    float* top_halo = d_new;
    float* bottom_halo = d_new + (size_t)(ny_local - 1) * NX;

    // =======================================================================
    // TODO N2  Halo exchange with NCCL. There is NO cudaStreamSynchronize and no host copy here:
    // the sends are enqueued in `stream`, after the kernel, so stream order does the waiting.
    //   * Open one group:  ncclGroupStart() ... ncclGroupEnd()
    //   * With the upper neighbor (if up >= 0):   ncclSend(top_owned, ...)    and ncclRecv(top_halo, ...)
    //   * With the lower neighbor (if down >= 0): ncclSend(bottom_owned, ...) and ncclRecv(bottom_halo, ...)
    // Each call moves NX floats (ncclFloat) on `stream`. Send and receive for the same neighbor are
    // both inside the group, so that two ranks sending to each other cannot block each other.
    // =======================================================================
    // one group so the two ranks' sends and recvs can't deadlock each other
    NCCL_CHECK(ncclGroupStart());
    if (up >= 0) {
      NCCL_CHECK(ncclSend(top_owned, NX, ncclFloat, up, comm, stream));
      NCCL_CHECK(ncclRecv(top_halo, NX, ncclFloat, up, comm, stream));
    }
    if (down >= 0) {
      NCCL_CHECK(ncclSend(bottom_owned, NX, ncclFloat, down, comm, stream));
      NCCL_CHECK(ncclRecv(bottom_halo, NX, ncclFloat, down, comm, stream));
    }
    NCCL_CHECK(ncclGroupEnd());

    // =======================================================================
    // TODO N3  Global residual on the GPU. d_res holds this rank's sum of squared changes (one
    // double). Add the sums of all ranks IN PLACE with ncclAllReduce (ncclDouble, ncclSum, on
    // `stream`), so every rank ends up with the same total in d_res. Take the square root later,
    // on the host, after the sum.
    // =======================================================================
    NCCL_CHECK(ncclAllReduce(d_res, d_res, 1, ncclDouble, ncclSum, comm, stream));

    // ---- provided: the host looks at the residual only every 100 iterations and at the end.
    // That copy needs the stream to be finished, so it waits there and nowhere else.
    if ((it + 1) % 100 == 0 || it == iters - 1) {
      double global_res_sq = 0.0;
      CUDA_CHECK(cudaMemcpyAsync(&global_res_sq, d_res, sizeof(double), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      residual = sqrt(global_res_sq);
      if (rank == 0 && (it + 1) % 100 == 0) printf("iter %5d  residual %.6e\n", it + 1, residual);
    }

    std::swap(d_old, d_new);   // swap the roles, copy nothing
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  MPI_Barrier(MPI_COMM_WORLD);
  double total_ms = (MPI_Wtime() - t0) * 1000.0;

  // ---- provided: check values from the owned rows of the newest grid --------
  CUDA_CHECK(cudaMemcpy(h.data(), d_old, bytes, cudaMemcpyDeviceToHost));
  Sums s = local_sums(h, NY, NX, first_row, my_rows);
  double mine[3] = {s.sum, s.wsum, s.center}, total[3] = {0.0, 0.0, 0.0};
  MPI_Reduce(mine, total, 3, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  if (rank == 0) {
    printf("RESULT ny=%d nx=%d iters=%d ranks=%d residual=%.10e checksum=%.10e "
           "wchecksum=%.10e center=%.10e backend=nccl\n",
           NY, NX, iters, size, residual, total[0], total[1], total[2]);
    printf("TIMING total_ms=%.3f per_iter_ms=%.4f\n", total_ms, total_ms / iters);
  }

  if (comm) NCCL_CHECK(ncclCommDestroy(comm));
  CUDA_CHECK(cudaStreamDestroy(stream));
  CUDA_CHECK(cudaFree(d_old));
  CUDA_CHECK(cudaFree(d_new));
  CUDA_CHECK(cudaFree(d_res));
  MPI_Finalize();
  return 0;
}
