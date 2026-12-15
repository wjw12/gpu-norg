# Running `gpu-norg` on Modal

`tools/modal/mrun` runs `gpu-norg` tests, solves, and benchmarks on [Modal](https://modal.com)
cloud GPUs (`L4`, `A100-80GB`, `H100!`, `B200`). It is optional tooling; the `gpu_norg` package
has no Modal dependency.

## Usage

```bash
tools/modal/mrun jobs
tools/modal/mrun launch pytest --gpu L4
tools/modal/mrun launch bench --gpu 'H100!' --tasks benchmarks/tasks/h100.json
tools/modal/mrun status [RUN_ID]
tools/modal/mrun logs RUN_ID
tools/modal/mrun get RUN_ID --wait --to benchmarks/results/modal-h100
```

Results and checkpoints are stored on the Modal Volume `$GPU_NORG_MODAL_VOLUME` (default
`gpu-norg-runs`).
