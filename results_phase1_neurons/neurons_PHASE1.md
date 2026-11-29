# Phase 1: neurons

Does pretraining help forecast this real system? CRPS in normalised units, mean ± sd over seeds; lower is better.

## Small-data regime (verdict)

Windows: {'train': 100, 'val': 565, 'test': 1133}. Baselines (CRPS): Persistence 0.647; history mean 0.514.

| Size | Pretraining | From scratch | Fine-tuned | Fine-tuned / scratch | Coverage (fine-tuned) | Seeds | No fine-tuning | Coverage (scratch) | Best step scratch / fine-tuned |
|---|---|---|---|---|---|---|---|---|---|
| 8.5M | sims | 0.356 ± 0.000 | 0.350 ± 0.001 | 0.985 | 0.82 | scratch 3, finetune 3 | 0.460 | 0.79 | 400,475,425 / 125,150,175 |
| 8.5M | simtycho | 0.356 ± 0.000 | 0.349 ± 0.001 | 0.982 | 0.81 | scratch 3, finetune 3 | 0.408 | 0.79 | 400,475,425 / 125,125,150 |
| 8.5M | tycho | 0.356 ± 0.000 | 0.353 ± 0.002 | 0.992 | 0.81 | scratch 3, finetune 3 | 0.382 | 0.79 | 400,475,425 / 225,150,150 |

90% coverage by test recording (mean over windows and seeds; target 0.90):

| Recording | 8.5M finetune-simtycho | 8.5M finetune-tycho | 8.5M finetune | 8.5M scratch |
|---|---|---|---|---|
| 529179127 | 0.77 | 0.74 | 0.78 | 0.68 |
| 550455111 | 0.83 | 0.82 | 0.84 | 0.81 |
| 557984492 | 0.80 | 0.79 | 0.80 | 0.82 |
| 575302108 | 0.82 | 0.84 | 0.83 | 0.82 |
| 601273921 | 0.80 | 0.79 | 0.81 | 0.76 |
| 603592541 | 0.84 | 0.85 | 0.85 | 0.85 |
| 638056634 | 0.82 | 0.81 | 0.83 | 0.81 |
| 645689073 | 0.85 | 0.85 | 0.86 | 0.88 |
| 652092676 | 0.77 | 0.78 | 0.76 | 0.66 |
| 689388034 | 0.83 | 0.81 | 0.84 | 0.79 |

### Verdict (criteria fixed before running)

- **8.5M (sims): FAIL**
  - Pretraining helps (fine-tuned <= 0.90 x scratch): NO (0.350 vs 0.356 (ratio 0.985))
  - Beats persistence: yes (0.350 vs 0.647)
  - Beats the history mean: yes (0.350 vs 0.514)
  - Calibrated (90% range holds truth 80-95%): yes (0.82)
- **8.5M (simtycho): FAIL**
  - Pretraining helps (fine-tuned <= 0.90 x scratch): NO (0.349 vs 0.356 (ratio 0.982))
  - Beats persistence: yes (0.349 vs 0.647)
  - Beats the history mean: yes (0.349 vs 0.514)
  - Calibrated (90% range holds truth 80-95%): yes (0.81)
  - Beats the simulator-pretrained fine-tuned model: yes (0.349 vs 0.350)
- **8.5M (tycho): FAIL**
  - Pretraining helps (fine-tuned <= 0.90 x scratch): NO (0.353 vs 0.356 (ratio 0.992))
  - Beats persistence: yes (0.353 vs 0.647)
  - Beats the history mean: yes (0.353 vs 0.514)
  - Calibrated (90% range holds truth 80-95%): yes (0.81)
  - Beats the simulator-pretrained fine-tuned model: NO (0.353 vs 0.350)

## Full-data regime

Windows: {'train': 54144, 'val': 565, 'test': 1133}. Baselines (CRPS): Persistence 0.647; history mean 0.514.

| Size | Pretraining | From scratch | Fine-tuned | Fine-tuned / scratch | Coverage (fine-tuned) | Seeds | No fine-tuning | Coverage (scratch) | Best step scratch / fine-tuned |
|---|---|---|---|---|---|---|---|---|---|
| 8.5M | sims | 0.334 ± 0.000 | 0.335 ± 0.000 | 1.004 | 0.85 | scratch 3, finetune 3 | 0.460 | 0.85 | 5000,4750,5000 / 4500,4750,4750 |
| 8.5M | simtycho | 0.334 ± 0.000 | 0.335 ± 0.000 | 1.003 | 0.85 | scratch 3, finetune 3 | 0.408 | 0.85 | 5000,4750,5000 / 4500,4750,4750 |
| 8.5M | tycho | 0.334 ± 0.000 | 0.335 ± 0.000 | 1.002 | 0.85 | scratch 3, finetune 3 | 0.382 | 0.85 | 5000,4750,5000 / 5000,4750,4750 |

90% coverage by test recording (mean over windows and seeds; target 0.90):

| Recording | 8.5M finetune-simtycho | 8.5M finetune-tycho | 8.5M finetune | 8.5M scratch |
|---|---|---|---|---|
| 529179127 | 0.87 | 0.88 | 0.87 | 0.87 |
| 550455111 | 0.86 | 0.86 | 0.86 | 0.86 |
| 557984492 | 0.86 | 0.86 | 0.86 | 0.85 |
| 575302108 | 0.84 | 0.85 | 0.84 | 0.85 |
| 601273921 | 0.84 | 0.85 | 0.84 | 0.85 |
| 603592541 | 0.86 | 0.85 | 0.85 | 0.85 |
| 638056634 | 0.85 | 0.85 | 0.85 | 0.84 |
| 645689073 | 0.86 | 0.86 | 0.86 | 0.85 |
| 652092676 | 0.85 | 0.85 | 0.85 | 0.85 |
| 689388034 | 0.86 | 0.86 | 0.86 | 0.86 |
