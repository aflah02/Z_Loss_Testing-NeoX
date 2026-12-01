# Z-loss training tests

See the [latest H100 results](RESULTS.md) for the per-case report and first-step coefficient comparisons. The [reading guide](READING_GUIDE.md) traces the training code.

Run the full suite from the NeoX checkout with two CUDA GPUs, Docker with the NVIDIA runtime, and the local `gpt-neox:te` image.

```bash
bash logs/z_loss_testing/run_matrix.sh
```

List case names or select cases by name or shell pattern. A single-GPU case can run on either GPU.

```bash
bash logs/z_loss_testing/run_matrix.sh --list
GPU_DEVICES=1 bash logs/z_loss_testing/run_matrix.sh lm_fp32_on
bash logs/z_loss_testing/run_matrix.sh 'lm_*pp2*' 'rm_*'
```

`GPU_DEVICES` defaults to `0,1`. Set `GPT_NEOX_IMAGE` to use another NeoX development image with the branch's DeepSpeed fork. The runner uses the current checkout, generates small indexed datasets locally, and runs offline.

## Configuration coverage

The [matrix](configs/matrix.yml) pairs each profile with `z_loss: 0.0` and `z_loss: 0.025`. The [base config](configs/base.yml) runs two SGD steps on a two-layer transformer with two microbatches per update. The [LM data config](configs/lm.yml) masks every third target position. The [reward data config](configs/rm.yml) selects one chosen and one rejected score per example.

| Path | Cases |
| --- | --- |
| LM, standard CE | FP32, BF16, FP16 with FP32 CE, and native FP16 CE |
| LM, fused CE | FP32, BF16, and FP16 model outputs |
| LM parallelism | Single GPU, two tensor ranks, two data ranks, and one- and two-stage pipeline engines |
| Reward model | FP32, BF16, and FP16, plus FP32 tensor- and data-parallel runs |
| Coefficient controls | Omitted, explicit zero, `0.0001`, and `0.025`. An additional BF16 reward case uses `1.0` to make the contribution visible after rounding. |
| Validation and test | Periodic validation, final validation, and final test in every training case. Named and blended reporting also exercise validation before the first update. |
| W&B | Offline SDK runs cover FP32 LM coefficient controls, native FP16 tensor parallelism, two-stage FP32 pipelines, BF16 reward models, and named and blended evaluation. Other configurations exercise training with W&B disabled. |
| FP16 upcast warning | Each rank checks the training startup warning. Only rank zero should emit it, once, when native FP16 CE and Z-loss are both active in LM training. This includes two-stage pipelines. The FP16 reward case with the same flag checks that the warning is absent. |
| Rejected configurations | Native FP16 CE with BF16, native FP16 CE with fused CE, and reward modeling with the pipeline engine must each raise their designated error. |

## Assertions and artifacts

The runner passes each case through NeoX's launcher serializer, `NeoXArgs.get_deepspeed_main_args()`, and into `train.main`. On LM microbatches it gathers the vocabulary shards and independently computes masked cross entropy and squared log-sum-exp in FP64. On reward microbatches it checks the pairwise objective and the sum of the two selected squared scores.

Every optimizer step must complete and emit a finite `train/lm_loss`. With Z-loss active, the logger must also emit raw `train/z_loss` and the training objective `train/lm_loss_with_z_loss`. The suite checks the reduced metrics against microbatch references averaged across the contributing ranks. First-step controls compare the raw penalty at two coefficients using identical weights and inputs.

On W&B-enabled runs, the suite reads the history written by the offline SDK. It checks the logged losses at every step, including `train/z_loss_scaled = coefficient * train/z_loss` when active. The scaled value is computed in FP32 and can be visible even when the combined objective rounds to the base loss. Validation and test must report base loss and perplexity without any Z-loss metric. LM cases also inspect the coefficient passed into CE during evaluation.

Full runs also execute the branch's gradient, collective, saved-tensor, masking, logging, and pipeline regression tests. [Z-loss tests](https://github.com/aflah02/gpt-neox/blob/f980c3e08155c9555129eae0ea996d2c6a62a072/tests/model/test_z_loss.py) · [Fused CE tests](https://github.com/aflah02/gpt-neox/blob/f980c3e08155c9555129eae0ea996d2c6a62a072/tests/model/test_fused_cross_entropy.py)

Each invocation saves a timestamped directory under `runs/`. Open `summary.tsv` for outcomes, final loss values, and warning counts. A blank scaled-loss field means W&B or Z-loss was disabled. Every case retains its resolved `config.yml` and trainer `run.log`. Successful training cases save both updates, all evaluation events, and rank zero's upcast warnings in `metrics.json`. W&B-enabled cases also save the loss and evaluation history read from the SDK in `wandb_history.json`. Full runs save the pytest log and JUnit XML. A failed check makes the runner exit nonzero.
