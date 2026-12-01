# Z-loss verification, 2026-12-01

All 41 matrix cases produced their expected outcomes on two NVIDIA H100 PCIe GPUs. The run used NeoX `f980c3e` in `gpt-neox:te` with DeepSpeed `0.16.5+0c91f204`. [NeoX revision](https://github.com/aflah02/gpt-neox/commit/f980c3e08155c9555129eae0ea996d2c6a62a072) · [Per-case results](runs/20261201T204611Z-oS1nlN/summary.tsv)

| Check | Result |
| --- | --- |
| LM training | 26 configurations passed, including 8 DeepSpeed pipeline cases |
| Pairwise reward-model training | 12 configurations passed |
| Optimizer steps | 76 completed, 0 skipped, 0 NaN iterations |
| Evaluation | All 120 validation and 39 test records reported base loss and its perplexity, with Z-loss metrics absent |
| Offline W&B | Verified the SDK history for all 24 updates in 12 runs. All 14 updates with Z-loss active recorded raw, scaled, and combined losses. |
| Native FP16 CE warning | Two runs triggered it, one with tensor parallelism and one with pipeline parallelism. Each warned once on rank zero. All other runs completed their rank checks. |
| Unsupported configurations | All 3 raised their designated errors |
| Z-loss and fused CE regression tests | All 15 passed |

All 38 training and evaluation reports and all 12 offline W&B histories matched the previous completed run exactly. [Previous results](runs/20261201T202238Z-gqQIrV/summary.tsv)

At the first optimizer step, identical weights and tokens produced these metrics. The LM runs with omitted and explicit zero coefficients also matched through the second step, final validation, and test.

| Model | Z-loss coefficient | `train/lm_loss` | `train/z_loss` | `train/z_loss_scaled` | `train/lm_loss_with_z_loss` |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 LM | 0 | 6.223398 | — | — | — |
| FP32 LM | 0.0001 | 6.223398 | 39.038403 | 0.00390384 | 6.227302 |
| FP32 LM | 0.025 | 6.223398 | 39.038403 | 0.97596008 | 7.199358 |
| BF16 reward model | 0.025 | 0.72265625 | 0.02587890625 | 0.00064697 | 0.72265625 |
| BF16 reward model | 1.0 | 0.72265625 | 0.02587890625 | 0.02587890625 | 0.75 |

At the smaller coefficient, the BF16 reward objective rounded to the base loss. W&B still recorded the scaled contribution of `0.00064697`. [Reward-model W&B history](runs/20261201T204611Z-oS1nlN/rm_bf16_on/wandb_history.json)

The full run includes the resolved configurations, trainer logs, captured metrics, W&B histories, and pytest output. Earlier directories under `runs/` retain their historical results. [Full run](runs/20261201T204611Z-oS1nlN/) · [Pipeline W&B history](runs/20261201T204611Z-oS1nlN/lm_fp32_pp2_on/wandb_history.json) · [Regression test report](runs/20261201T204611Z-oS1nlN/z_loss_unit.log)
