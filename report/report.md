# Lab 4 Report: Two-GPU Jacobi

Bohdan Purtell, EEL4930. One page, so keep it tight. Export to PDF for Canvas.

## 1. check.sh output for both sizes

```
TODO paste outputs/ check for 1024x1024
TODO paste outputs/ check for 1001x1333
```

Why 1001 rows: TODO (it doesn't split evenly, so it tests the extra-row handling in TODO 1)

## 2. Break it

```
TODO paste outputs/breakit_check.txt
```

What changed and why the seam rows matter: TODO

## 3. Timing

| | 1 GPU | 2 GPUs |
|---|---:|---:|
| median `per_iter_ms` | | |
| speedup | 1.00 | |
| efficiency | | |

Is it 2x? Two reasons it's below 2: TODO

## 4. Bytes per iteration

Each rank sends two rows of 4096 floats. TODO: work out the number (and think about whether the edge ranks really send two).

## 5. Rows the edge ranks skip

TODO

## 6. AI disclosure

TODO: tool, task, what I kept or changed, how I checked it.

## NCCL extension (extra credit)

- median `per_iter_ms` NCCL vs MPI, and the ratio: TODO
- Why is it safe that nothing waits for the kernel before the first `ncclSend`? TODO
- After `ncclGroupEnd` returns, is the halo there yet? When does the host first wait, and why only every 100 iters? TODO
