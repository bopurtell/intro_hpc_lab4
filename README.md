# Lab 4: Two-GPU Jacobi with a Halo Exchange

The Module 6 Jacobi solver split across two GPUs: one MPI rank per GPU, each rank owns a block of rows, and the edge rows (halos) get swapped every iteration with `MPI_Sendrecv`. The global residual uses `MPI_Allreduce`. `jacobi_nccl.cu` is the NCCL extension (extra credit), which does the same exchange and reduction with NCCL inside a CUDA stream.

## Build and run

On a node with two L4s, not the login node:

```bash
srun --account=eel4930 --partition=hpg-turin --gres=gpu:l4:2 --ntasks=2 \
     --cpus-per-task=4 --mem=32G --time=01:00:00 --pty bash -i
module load cuda/13.2.1 gcc/14.2.0 openmpi/5.0.10
module load nccl/20.11      # extension only, load it last
make && make nccl

./jacobi_single 1024 1024 500 > single.out
mpirun -np 2 ./jacobi_mpi 1024 1024 500 > mpi2.out
./check.sh single.out mpi2.out
```

`run_lab4.slurm` does all of it: builds, runs both check sizes, the break-it run and the timing, and writes a log to `logs/`. Use `sbatch run_lab4.slurm`, or `NCCL=1 sbatch run_lab4.slurm` to include NCCL. Inside an allocation you can run `bash run_lab4.slurm` instead.

Environment: 2x NVIDIA L4 on node c1105a-s5 (PCIe only, on different NUMA nodes), driver 580.178.04, CUDA 13.2 (V13.2.78), gcc 14.2.0, Open MPI 5.0.10, NCCL from nccl/20.11.

## Results

All output below is from `logs/lab4-interactive-20261214_083959.out`.

### Correctness

`check.sh` compares the residual, checksum, weighted checksum and center value against the 1 GPU run (relative tolerance 1e-6).

| Size | Row split (rank 0 / rank 1) | MPI | NCCL |
|---|---|---|---|
| 1024 x 1024, 500 iters | 0-511 / 512-1023 | PASS (rel diff 0 on all 4) | PASS (rel diff 0 on all 4) |
| 1001 x 1333, 500 iters | 0-500 / 501-1000 | PASS (rel diff 0 on all 4) | PASS (rel diff 0 on all 4) |

1001 rows doesn't split evenly, so rank 0 gets the extra row. That checks that `first_row` and `my_rows` are right when the split is uneven.

### Break it

I built with `-DBREAK_IT`, which drops both `MPI_Sendrecv` calls, into a separate binary and ran the 1024 size:

```
  residual    1 GPU 1.0249742265e+01   multi 1.0118360751e+01   rel diff 1.28e-02   MISMATCH
  checksum    1 GPU 5.1070659164e+05   multi 4.9864307421e+05   rel diff 2.36e-02   MISMATCH
  wchecksum   1 GPU 7.4213449430e+09   multi 7.3357173251e+09   rel diff 1.15e-02   MISMATCH
  center      1 GPU 5.0428926945e-01   multi 2.5185886770e-02   rel diff 9.50e-01   MISMATCH
FAIL
```

All four values are wrong. The center point (row 512) is rank 1's first owned row, right on the seam, so it's off by 95%.

### Timing

4096 x 4096, 2000 iterations, median of 3 runs. `per_iter_ms` is the wall time of the whole iteration loop divided by 2000. For MPI that loop is the kernel, the halo exchange (device to host copy, `MPI_Sendrecv`, host to device copy), the residual copy and the `MPI_Allreduce`. For NCCL it's the kernel, the NCCL exchange and the allreduce in the stream, plus a host sync every 100 iterations. Setup, the initial copies and the final check sums aren't included.

| | 1 GPU | 2 GPUs (MPI) | 2 GPUs (NCCL) |
|---|---:|---:|---:|
| runs (ms) | 0.7993, 0.8008, 0.7944 | 0.4130, 0.4140, 0.4101 | 0.4014, 0.4029, 0.3977 |
| median `per_iter_ms` | 0.7993 | 0.4130 | 0.4014 |
| speedup vs 1 GPU | 1.00 | 1.935 | 1.991 |
| efficiency (speedup / 2) | 1.00 | 0.968 | 0.996 |

NCCL vs MPI: 0.4130 / 0.4014 = 1.029, so NCCL is about 3% faster.

## Problem encountered

The first time I ran the script inside my 2-GPU allocation (through an `srun` step), every MPI run failed before my code even started:

```
There are not enough slots available in the system to satisfy the 2
slots that were requested by the application:
  ./jacobi_mpi
```

The job had 2 tasks, but the `srun` step I was running in only had 1, so Slurm set `SLURM_NTASKS=1` and Open MPI decided it was only allowed to start 1 process. The node still had both GPUs and 8 CPUs. I fixed it in `run_lab4.slurm`: when `SLURM_NTASKS` is less than 2, the script adds `--map-by :OVERSUBSCRIBE` to `mpirun`. Under a normal `sbatch` run it's 2 and nothing changes. After that both sizes passed.

## AI use

I used an AI coding assistant (Claude Code) for most of this lab. It wrote the code for all four TODOs in `jacobi_mpi.cu` and the three NCCL TODOs in `jacobi_nccl.cu`, the `BREAK_IT` switch for the break-it run, and `run_lab4.slurm` (marked AI-ASSISTED in its header). It also wrote this README, including the results tables, and drafted the report answers. It ran the builds and tests inside my Slurm allocation. Every number here comes from that run's log, cited above. `jacobi_single.cu`, `jacobi_common.cuh`, `Makefile` and `check.sh` are the provided files and weren't changed.
