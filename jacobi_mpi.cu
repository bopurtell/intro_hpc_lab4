// University of Florida
// Author: Bohdan Purtell
// Course: EEL4930, Intro to HPC / GPU Computing, Lab 4
// Module: "jacobi_mpi.cu"
// Two-GPU Jacobi, one MPI rank per GPU, halo rows swapped with MPI_Sendrecv
// usage: mpirun -np 2 ./jacobi_mpi [NY NX ITERS]   (default 4096 4096 2000)
#include <mpi.h>

#include <cstring>
#include <utility>

#include "jacobi_common.cuh"

// 0 = stage halos through host buffers, 1 = pass device pointers (cuda-aware mpi)
#ifndef CUDA_AWARE_MPI
#define CUDA_AWARE_MPI 0
#endif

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

  // TODO 1: pick the gpu and split the rows
  int local_rank = 0, my_rows = NY, first_row = 0;

  // node-local rank picks the gpu
  MPI_Comm node;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
  MPI_Comm_rank(node, &local_rank);
  MPI_Comm_free(&node);
  int ndev = 0;
  CUDA_CHECK(cudaGetDeviceCount(&ndev));
  CUDA_CHECK(cudaSetDevice(local_rank % ndev));

  // first NY % size ranks get one extra row
  // e.g. NY=1001: rank 0 owns rows 0-500, rank 1 owns 501-1000
  int base = NY / size, extra = NY % size;
  my_rows = base + (rank < extra ? 1 : 0);
  first_row = rank * base + (rank < extra ? rank : extra);

  // edge ranks skip the fixed top / bottom rows
  int ny_local = my_rows + 2;                         // owned rows plus two halos
  int y_begin = (rank == 0) ? 2 : 1;
  int y_end = (rank == size - 1) ? ny_local - 3 : ny_local - 2;
  printf("rank %d of %d: local_rank %d, owns global rows %d to %d (%d rows)\n", rank, size,
         local_rank, first_row, first_row + my_rows - 1, my_rows);

  // allocate and init (both arrays start the same)
  std::vector<float> h;
  init_local(h, NY, NX, first_row, my_rows);
  size_t bytes = (size_t)ny_local * NX * sizeof(float);
  size_t row_bytes = (size_t)NX * sizeof(float);
  float *d_old, *d_new;
  double* d_res;
  CUDA_CHECK(cudaMalloc(&d_old, bytes));
  CUDA_CHECK(cudaMalloc(&d_new, bytes));
  CUDA_CHECK(cudaMalloc(&d_res, sizeof(double)));
  CUDA_CHECK(cudaMemcpy(d_old, h.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_new, h.data(), bytes, cudaMemcpyHostToDevice));
  std::vector<float> h_send_up(NX), h_send_down(NX), h_recv_up(NX), h_recv_down(NX);

  double residual = 0.0;
  CUDA_CHECK(cudaDeviceSynchronize());
  MPI_Barrier(MPI_COMM_WORLD);
  double t0 = MPI_Wtime();

  for (int it = 0; it < iters; ++it) {
    CUDA_CHECK(cudaMemset(d_res, 0, sizeof(double)));
    launch_jacobi_step(d_old, d_new, NX, y_begin, y_end, d_res);
    CUDA_CHECK(cudaDeviceSynchronize());   // boundary rows done before we send them

    // TODO 2: neighbors and halo pointers into d_new
    // edge ranks get MPI_PROC_NULL so their half of the Sendrecv is a no-op
    int up = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
    int down = (rank < size - 1) ? rank + 1 : MPI_PROC_NULL;
    float* top_halo = d_new;                                  // local row 0
    float* top_owned = d_new + (size_t)NX;                    // local row 1
    float* bottom_owned = d_new + (size_t)my_rows * NX;       // local row my_rows
    float* bottom_halo = d_new + (size_t)(my_rows + 1) * NX;  // local row my_rows+1

    // copy the rows we send to the host
    float *send_up, *send_down, *recv_up, *recv_down;
#if CUDA_AWARE_MPI
    send_up = top_owned;   send_down = bottom_owned;
    recv_up = top_halo;    recv_down = bottom_halo;
#else
    send_up = h_send_up.data();   send_down = h_send_down.data();
    recv_up = h_recv_up.data();   recv_down = h_recv_down.data();
    if (up != MPI_PROC_NULL)
      CUDA_CHECK(cudaMemcpy(send_up, top_owned, row_bytes, cudaMemcpyDeviceToHost));
    if (down != MPI_PROC_NULL)
      CUDA_CHECK(cudaMemcpy(send_down, bottom_owned, row_bytes, cudaMemcpyDeviceToHost));
#endif

    // TODO 3: halo exchange
    // -DBREAK_IT drops it for the break-it run (easier than commenting it out lol)
#ifndef BREAK_IT
    // last owned row goes down, row from above lands in the top halo
    MPI_Sendrecv(send_down, NX, MPI_FLOAT, down, 0,
                 recv_up, NX, MPI_FLOAT, up, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    // first owned row goes up, row from below lands in the bottom halo
    MPI_Sendrecv(send_up, NX, MPI_FLOAT, up, 1,
                 recv_down, NX, MPI_FLOAT, down, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
#endif

#if !CUDA_AWARE_MPI
    // received rows back into the halos
    if (up != MPI_PROC_NULL)
      CUDA_CHECK(cudaMemcpy(top_halo, recv_up, row_bytes, cudaMemcpyHostToDevice));
    if (down != MPI_PROC_NULL)
      CUDA_CHECK(cudaMemcpy(bottom_halo, recv_down, row_bytes, cudaMemcpyHostToDevice));
#endif

    double local_res_sq = 0.0;
    CUDA_CHECK(cudaMemcpy(&local_res_sq, d_res, sizeof(double), cudaMemcpyDeviceToHost));

    // TODO 4: global residual, sum the squares first and sqrt once after
    double global_res_sq = 0.0;
    MPI_Allreduce(&local_res_sq, &global_res_sq, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    residual = sqrt(global_res_sq);
    if (rank == 0 && (it + 1) % 100 == 0) printf("iter %5d  residual %.6e\n", it + 1, residual);

    std::swap(d_old, d_new);   // swap pointers, no copy
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  MPI_Barrier(MPI_COMM_WORLD);
  double total_ms = (MPI_Wtime() - t0) * 1000.0;

  // check values from each rank's owned rows, summed on rank 0
  CUDA_CHECK(cudaMemcpy(h.data(), d_old, bytes, cudaMemcpyDeviceToHost));
  Sums s = local_sums(h, NY, NX, first_row, my_rows);
  double mine[3] = {s.sum, s.wsum, s.center}, total[3] = {0.0, 0.0, 0.0};
  MPI_Reduce(mine, total, 3, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  if (rank == 0) {
    printf("RESULT ny=%d nx=%d iters=%d ranks=%d residual=%.10e checksum=%.10e "
           "wchecksum=%.10e center=%.10e\n",
           NY, NX, iters, size, residual, total[0], total[1], total[2]);
    printf("TIMING total_ms=%.3f per_iter_ms=%.4f\n", total_ms, total_ms / iters);
  }

  CUDA_CHECK(cudaFree(d_old));
  CUDA_CHECK(cudaFree(d_new));
  CUDA_CHECK(cudaFree(d_res));
  MPI_Finalize();
  return 0;
}
