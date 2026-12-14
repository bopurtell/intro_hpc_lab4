#!/bin/bash
# University of Florida
# Author: Bohdan Purtell
# Course: EEL4930, Intro to HPC / GPU Computing, Lab 4
# Module: "run_lab4.slurm"
# Builds, runs both check sizes, the break-it experiment and the 1 vs 2 GPU timing.
#
# AI-ASSISTED: this script was written with an AI coding assistant to streamline
# running every check and timing case in one go. Verified by running it in a
# 2x L4 allocation on HiPerGator; output is in logs/.
#
# Run from lab4/:
#   sbatch run_lab4.slurm [all|test|breakit|bench]   # default all
#   NCCL=1 sbatch run_lab4.slurm                     # also the NCCL extension
#   bash run_lab4.slurm                              # inside an srun allocation
#
#SBATCH --job-name=lab4
#SBATCH --account=eel4930
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:2
#SBATCH --nodes=1
#SBATCH --ntasks=2                   # one MPI rank per GPU
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

set -u
MODE=${1:-all}
NCCL=${NCCL:-0}
REPEATS=${REPEATS:-3}               # handout wants median of 3
BENCH="4096 4096 2000"              # timing size from the handout
SIZES=("1024 1024 500" "1001 1333 500")   # 1001 doesn't split evenly

# same trick as lab 3: under sbatch $0 is a spool copy, so use the submit dir
here=$(cd "$(dirname "$0")" && pwd)
if [[ -f $here/Makefile ]]; then
  cd "$here"
  mkdir -p logs
  exec > >(tee "logs/lab4-interactive-$(date +%Y%m%d_%H%M%S).out") 2>&1
else
  cd "${SLURM_SUBMIT_DIR:-.}"
fi
[[ -f Makefile && -f jacobi_mpi.cu ]] || { echo "run this from the lab4/ dir"; exit 2; }
mkdir -p outputs
status=0

# inside an srun shell slurm says NTASKS=1 and mpirun won't start 2 ranks
MPIRUN=(mpirun -np 2)
[[ ${SLURM_NTASKS:-2} -lt 2 ]] && MPIRUN+=(--map-by :OVERSUBSCRIBE)

module purge
module load cuda/13.2.1 gcc/14.2.0 openmpi/5.0.10
[[ $NCCL == 1 ]] && module load nccl/20.11     # handout says load this one last
module list 2>&1

echo "== Environment =="
date
hostname
nvidia-smi --query-gpu=index,name,driver_version,compute_cap,memory.total --format=csv
nvidia-smi topo -m                  # should show the 2 L4s on PCIe, no NVLink
nvcc --version | tail -2
mpirun --version | head -1
echo "mode=$MODE nccl=$NCCL repeats=$REPEATS job=${SLURM_JOB_ID:-none}"
echo

echo "== Build =="
make clean && make || { echo "BUILD FAILED"; exit 1; }
if [[ $NCCL == 1 ]]; then make nccl || { echo "NCCL BUILD FAILED"; status=1; }; fi
echo

run() {  # echo the cmd, run it, note failures (but keep going)
  echo "\$ $*"
  "$@" || { echo ">> FAILED (exit $?): $*"; status=1; }
  echo
}

median() { sort -g | awk '{a[NR]=$1} END {if (NR==0) exit 1; print (NR%2) ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2}'; }

# tag for output filenames: "1024 1024 500" -> 1024x1024_500
tag() { set -- $1; echo "${1}x${2}_${3}"; }

if [[ $MODE == all || $MODE == test ]]; then
  echo "== Correctness: 1 GPU vs 2 GPUs =="
  for sz in "${SIZES[@]}"; do
    t=$(tag "$sz")
    echo "--- $sz"
    ./jacobi_single $sz > "outputs/single_$t.out" || { echo ">> FAILED single $sz"; status=1; }
    "${MPIRUN[@]}" ./jacobi_mpi $sz > "outputs/mpi2_$t.out" || { echo ">> FAILED mpi $sz"; status=1; }
    grep -h '^rank' "outputs/mpi2_$t.out"    # sanity: who owns which rows
    run ./check.sh "outputs/single_$t.out" "outputs/mpi2_$t.out"
    if [[ $NCCL == 1 && -x jacobi_nccl ]]; then
      "${MPIRUN[@]}" ./jacobi_nccl $sz > "outputs/nccl2_$t.out" || { echo ">> FAILED nccl $sz"; status=1; }
      run ./check.sh "outputs/single_$t.out" "outputs/nccl2_$t.out"
    fi
  done
fi

if [[ $MODE == all || $MODE == breakit ]]; then
  echo "== Break it: no halo exchange (-DBREAK_IT), 1024 size =="
  # separate binary so the real jacobi_mpi never gets clobbered
  nvcc -O2 -std=c++17 -arch=sm_89 -lineinfo -DBREAK_IT -ccbin mpicxx jacobi_mpi.cu -o jacobi_mpi_broken \
    || { echo ">> FAILED to build break-it binary"; status=1; }
  t=$(tag "${SIZES[0]}")
  [[ -f outputs/single_$t.out ]] || ./jacobi_single ${SIZES[0]} > "outputs/single_$t.out"
  "${MPIRUN[@]}" ./jacobi_mpi_broken ${SIZES[0]} > "outputs/breakit_$t.out"
  echo "\$ ./check.sh outputs/single_$t.out outputs/breakit_$t.out   (FAIL expected here)"
  ./check.sh "outputs/single_$t.out" "outputs/breakit_$t.out" | tee outputs/breakit_check.txt
  echo
fi

if [[ $MODE == all || $MODE == bench ]]; then
  echo "== Timing: $BENCH, $REPEATS runs each, median per_iter_ms =="
  s_times=() m_times=() n_times=()
  pit() { sed -n 's/^TIMING.*per_iter_ms=\([0-9.]*\).*/\1/p'; }
  for r in $(seq 1 "$REPEATS"); do
    echo "--- run $r"
    out=$(./jacobi_single $BENCH) || { echo ">> FAILED single run $r"; status=1; }
    grep -E '^(RESULT|TIMING)' <<<"$out"; s_times+=("$(pit <<<"$out")")
    out=$("${MPIRUN[@]}" ./jacobi_mpi $BENCH) || { echo ">> FAILED mpi run $r"; status=1; }
    grep -E '^(RESULT|TIMING)' <<<"$out"; m_times+=("$(pit <<<"$out")")
    if [[ $NCCL == 1 && -x jacobi_nccl ]]; then
      out=$("${MPIRUN[@]}" ./jacobi_nccl $BENCH) || { echo ">> FAILED nccl run $r"; status=1; }
      grep -E '^(RESULT|TIMING)' <<<"$out"; n_times+=("$(pit <<<"$out")")
    fi
  done
  echo
  smed=$(printf '%s\n' "${s_times[@]}" | median)
  mmed=$(printf '%s\n' "${m_times[@]}" | median)
  echo "== Timing summary (per_iter_ms) =="
  echo "1 GPU      runs: ${s_times[*]}   median $smed"
  echo "2 GPU MPI  runs: ${m_times[*]}   median $mmed"
  awk -v s="$smed" -v m="$mmed" 'BEGIN {if (m > 0) printf "speedup = %.3f   efficiency = %.3f\n", s/m, s/m/2}'
  if [[ ${#n_times[@]} -gt 0 ]]; then
    nmed=$(printf '%s\n' "${n_times[@]}" | median)
    echo "2 GPU NCCL runs: ${n_times[*]}   median $nmed"
    awk -v m="$mmed" -v n="$nmed" 'BEGIN {if (n > 0) printf "MPI/NCCL ratio = %.3f\n", m/n}'
  fi
fi

echo
echo "overall status=$status"
exit "$status"
