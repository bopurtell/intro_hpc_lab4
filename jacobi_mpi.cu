// University of Florida
// Author: Bohdan Purtell
// Course: EEL4930, Intro to HPC / GPU Computing, Lab 4
// Module: "jacobi_mpi.cu"
// Two-GPU Jacobi, one MPI rank per GPU, halo rows swapped with MPI_Sendrecv
// original handout header below
//
// jacobi_mpi.cu  (Lab 4, Jacobi version)  STUDENT STARTER
//
// Jacobi on several GPUs: one MPI rank per GPU, rows split into partitions,
// halo rows exchanged with MPI_Sendrecv. Everything is written for you except
// four short pieces marked  TODO 1  to  TODO 4. Search for "TODO".
//
// Usage: mpirun -np 2 ./jacobi_mpi [NY NX ITERS]    (default 4096 4096 2000)
//        (on the cluster the batch script launches it for you)
#include <mpi.h>

#include <cstring>
#include <utility>

#include "jacobi_common.cuh"

// 0: copy halo rows through small host buffers (works with any MPI).
// 1: hand device pointers straight to MPI (needs a CUDA-aware MPI build).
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

  // =========================================================================
  // TODO 1  Pick the GPU and split the rows.
  //
  // (a) Device. Use the NODE-LOCAL rank, not the global rank. Find it with
  //         MPI_Comm node;
  //         MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
  //                             MPI_INFO_NULL, &node);
  //         MPI_Comm_rank(node, &local_rank);
  //     then call cudaSetDevice(local_rank % number_of_visible_GPUs).
  //     (cudaGetDeviceCount gives the number of visible GPUs.)
  //
  // (b) Rows. The grid has NY global rows (edge rows included). Give every rank
  //     a block of consecutive rows. NY may not divide evenly: the first
  //     (NY % size) ranks own one extra row.
  //       my_rows   = number of rows this rank owns
  //       first_row = global number of the first row this rank owns
  // =========================================================================
  int local_rank = 0, my_rows = NY, first_row = 0;

  // (a) node-local rank picks the gpu
  MPI_Comm node;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
  MPI_Comm_rank(node, &local_rank);
  MPI_Comm_free(&node);
  int ndev = 0;
  CUDA_CHECK(cudaGetDeviceCount(&ndev));
  CUDA_CHECK(cudaSetDevice(local_rank % ndev));

  // (b) first NY % size ranks get one extra row
  // e.g. NY=1001: rank 0 owns rows 0-500, rank 1 owns 501-1000
  int base = NY / size, extra = NY % size;
  my_rows = base + (rank < extra ? 1 : 0);
  first_row = rank * base + (rank < extra ? rank : extra);

  // ---- provided: local array size and the rows this rank updates ----------
  int ny_local = my_rows + 2;                         // owned rows plus two halos
  int y_begin = (rank == 0) ? 2 : 1;                  // rank 0 skips fixed global row 0
  int y_end = (rank == size - 1) ? ny_local - 3 : ny_local - 2;  // last rank skips row NY-1
  printf("rank %d of %d: local_rank %d, owns global rows %d to %d (%d rows)\n", rank, size,
         local_rank, first_row, first_row + my_rows - 1, my_rows);

  // ---- provided: allocate and initialize ----------------------------------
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
    // ---- provided: compute the new grid ------------------------------------
    CUDA_CHECK(cudaMemset(d_res, 0, sizeof(double)));
    launch_jacobi_step(d_old, d_new, NX, y_begin, y_end, d_res);
    CUDA_CHECK(cudaDeviceSynchronize());   // the boundary rows are now complete

    // =======================================================================
    // TODO 2  Neighbors and halo pointers (all in the NEW array, d_new).
    //
    //   up, down      rank of the neighbor above and below, or MPI_PROC_NULL
    //                 when there is none (first rank has no up, last has no down)
    //   top_owned     first owned row of d_new            (sent UP)
    //   bottom_owned  last owned row of d_new             (sent DOWN)
    //   top_halo      halo row above the owned rows       (filled from UP)
    //   bottom_halo   halo row below the owned rows       (filled from DOWN)
    //
    // Each is a pointer into d_new. A row has NX floats, and the local rows are
    // numbered as in the picture at the top of jacobi_common.cuh.
    // (d_new changes every iteration, so this is recomputed inside the loop.)
    // =======================================================================
    // edge ranks get MPI_PROC_NULL so their half of the Sendrecv is a no-op
    int up = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
    int down = (rank < size - 1) ? rank + 1 : MPI_PROC_NULL;
    // local rows: 0 top halo, 1..my_rows owned, my_rows+1 bottom halo
    float* top_halo = d_new;                                  // local row 0
    float* top_owned = d_new + (size_t)NX;                    // local row 1
    float* bottom_owned = d_new + (size_t)my_rows * NX;       // local row my_rows
    float* bottom_halo = d_new + (size_t)(my_rows + 1) * NX;  // local row my_rows+1

    // ---- provided: choose the buffers MPI will use --------------------------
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

    // =======================================================================
    // TODO 3  Halo exchange: two MPI_Sendrecv calls, each with NX floats.
    //
    //   call 1: send send_down to DOWN, receive recv_up   from UP    (tag 0)
    //   call 2: send send_up   to UP,   receive recv_down from DOWN  (tag 1)
    //
    // Use MPI_FLOAT, MPI_COMM_WORLD and MPI_STATUS_IGNORE. A neighbor of
    // MPI_PROC_NULL makes that half of the call do nothing.
    // =======================================================================
#ifndef BREAK_IT
    // 1: my last owned row goes down, the row above me comes into my top halo
    MPI_Sendrecv(send_down, NX, MPI_FLOAT, down, 0,
                 recv_up, NX, MPI_FLOAT, up, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    // 2: my first owned row goes up, the row below me comes into my bottom halo
    MPI_Sendrecv(send_up, NX, MPI_FLOAT, up, 1,
                 recv_down, NX, MPI_FLOAT, down, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
#endif
    // break-it: building with -DBREAK_IT drops the exchange (run_lab4.slurm breakit)
    // easier than commenting the calls out and forgetting to put them back lol

#if !CUDA_AWARE_MPI
    // ---- provided: copy the received rows into the halos --------------------
    if (up != MPI_PROC_NULL)
      CUDA_CHECK(cudaMemcpy(top_halo, recv_up, row_bytes, cudaMemcpyHostToDevice));
    if (down != MPI_PROC_NULL)
      CUDA_CHECK(cudaMemcpy(bottom_halo, recv_down, row_bytes, cudaMemcpyHostToDevice));
#endif

    // ---- provided: this rank's sum of squared changes -----------------------
    double local_res_sq = 0.0;
    CUDA_CHECK(cudaMemcpy(&local_res_sq, d_res, sizeof(double), cudaMemcpyDeviceToHost));

    // =======================================================================
    // TODO 4  Global residual. Every rank needs the SAME value to decide what
    // to do next. Add the local sums of all ranks (MPI_Allreduce with MPI_SUM
    // on one MPI_DOUBLE), and take the square root ONCE, after the sum.
    // =======================================================================
    // sum the squares first, sqrt once after
    double global_res_sq = 0.0;
    MPI_Allreduce(&local_res_sq, &global_res_sq, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    residual = sqrt(global_res_sq);
    if (rank == 0 && (it + 1) % 100 == 0) printf("iter %5d  residual %.6e\n", it + 1, residual);

    std::swap(d_old, d_new);   // swap the roles, copy nothing
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  MPI_Barrier(MPI_COMM_WORLD);
  double total_ms = (MPI_Wtime() - t0) * 1000.0;

  // ---- provided: check values from the owned rows of the newest grid --------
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
