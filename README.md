# Lab 4: Two-GPU Jacobi with a Halo Exchange

Takes the one-GPU Jacobi solver from Module 6 and splits the grid across **two L4 GPUs**: one MPI rank per GPU, each owns a block of rows, and they swap their edge rows (halos) every iteration with `MPI_Sendrecv`. The global residual comes from `MPI_Allreduce`. The 2-GPU answer gets checked against the 1-GPU one with the provided `check.sh`.

The handout (original README, untouched starter files) lives separately in `../lab4_handout/`. This repo is just my submission.

## Files

| File | What it is |
|---|---|
| `jacobi_mpi.cu` | **my code**, the four TODOs (+ a `BREAK_IT` switch for the break-it experiment) |
| `jacobi_nccl.cu` | NCCL extension, TODO N1 to N3 (extra credit for 4930) |
| `run_lab4.slurm` | my Slurm script: build, both check sizes, break-it, timing w/ medians |
| `outputs/` | `.out` files from the check, break-it and timing runs |
| `logs/` | full Slurm / interactive logs |
| `report/report.md` | draft of the one-page report (gets exported to PDF) |
| `jacobi_single.cu`, `jacobi_common.cuh`, `Makefile`, `check.sh` | provided, unchanged |

## Build and run

**Not on the login node**, ever. Do it in a GPU job or an interactive allocation:

```bash
# interactive, 2 L4s on one node
srun --account=eel4930 --partition=hpg-turin --gres=gpu:l4:2 --ntasks=2 \
     --cpus-per-task=4 --mem=32G --time=01:00:00 --pty bash -i

module load cuda/13.2.1 gcc/14.2.0 openmpi/5.0.10
module load nccl/20.11                # only for the extension, and load it last
make
./jacobi_single 1024 1024 500 > outputs/single.out
mpirun -np 2 ./jacobi_mpi 1024 1024 500 > outputs/mpi2.out
./check.sh outputs/single.out outputs/mpi2.out     # PASS or FAIL
```

Quick sanity check from the handout: `./jacobi_single 256 300 200` should give about `residual=3.7430033188e+00 checksum=3.6375183822e+04`.

Or just let the script do all of it:

```bash
sbatch run_lab4.slurm               # test + breakit + bench  -> logs/lab4-<jobid>.out
sbatch run_lab4.slurm test          # just the two check sizes
NCCL=1 sbatch run_lab4.slurm        # also the NCCL extension
bash run_lab4.slurm                 # inside an srun allocation instead
```

## Environment

TODO: fill in from the log (node, GPU x2, driver, nvcc, gcc, openmpi, topology from `nvidia-smi topo -m`).

## Results

### Correctness

| Size | Why | 2 GPU MPI | 2 GPU NCCL |
|---|---|---|---|
| 1024 x 1024, 500 iters | splits evenly | TODO | TODO |
| 1001 x 1333, 500 iters | 1001 rows is odd so rank 0 gets the extra row | TODO | TODO |

### Break it

Built with `-DBREAK_IT` (no `MPI_Sendrecv` at all) into a separate binary, so I never had to hand-edit the real code and remember to put it back. Output is in `outputs/breakit_check.txt`. TODO: what mismatched.

### Timing

4096 x 4096, 2000 iterations, median of 3 runs (`TIMING per_iter_ms`):

| | 1 GPU | 2 GPUs (MPI) | 2 GPUs (NCCL) |
|---|---:|---:|---:|
| median `per_iter_ms` | TODO | TODO | TODO |
| speedup | 1.00 | TODO | TODO |
| efficiency (speedup / 2) | 1.00 | TODO | TODO |

## Problems encountered

TODO (hopefully nothing this time, unlike the lab 1 node getting yeeted)

## AI use

<!-- edit this to match what actually happened -->

I used an AI coding assistant (Claude Code). It wrote the four TODOs in `jacobi_mpi.cu` (device pick + row split, neighbors/halo pointers, the two `MPI_Sendrecv` calls, the `MPI_Allreduce`), set up this repo layout, wrote `run_lab4.slurm` (marked AI-ASSISTED in its header), added the `BREAK_IT` guard, and drafted this README and the report skeleton. TODO: what I changed, and how I checked it (check.sh PASS on both sizes, logs in `logs/`).
