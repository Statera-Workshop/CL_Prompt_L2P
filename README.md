# CL_Prompt_L2P

**PAI-SG Phase 11 `L2P` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| L2P | no function code (learning algorithm); trained model: `perception.observed_attribute` | supervised (continual) on a frozen public ViT-B/16 | adapted, S budget | pass | 0.415 | 5 / 5 |

## Method

Pool of 10 prompts (length 5), top-4 by key matching, prepended to the tokens. Frozen backbone: timm `vit_base_patch16_224.augreg_in21k` (not redistributed). Reference: a linear head trained task by task on the same frozen features; minimum = reference + 0.01. A linear head with the same masked loss is reported as `ref_seq_linear_masked`.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Wang et al., Learning to prompt for continual learning, CVPR 2022

## Results

Data: FashionLetters36 object crops (36 classes, 14,400 train / 3,600 test), 6 tasks of 6 classes, class order = seed permutation.

Value: final average accuracy over the 6 tasks, all 36 classes compete (class-incremental).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `cl_l2p_v2` | 0.415 | 0.182 | 0.192 | 0.996 -> 0.209 | pass |
| 778 | `cl_l2p_v2_s778` | 0.520 | 0.161 | 0.171 | 1.006 -> 0.179 | pass |
| 779 | `cl_l2p_v2_s779` | 0.461 | 0.161 | 0.171 | 1.155 -> 0.178 | pass |
| 780 | `cl_l2p_v2_s780` | 0.360 | 0.156 | 0.166 | 1.100 -> 0.202 | pass |
| 781 | `cl_l2p_v2_s781` | 0.557 | 0.165 | 0.175 | 1.140 -> 0.190 | pass |

All 5 finished seeds: mean 0.463, range 0.360 - 0.557 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| vit | vit_base_patch16_224.augreg_in21k |
| timm | 1.0.32 |
| ref_seq_linear | 0.1818 |
| ref_seq_linear_masked | 0.3844 |
| til | [0.7609, 0.9598, 0.816, 0.9367, 0.9615, 0.9626] |
| cil | [0.2174, 0.3853, 0.3889, 0.4172, 0.6254, 0.4569] |
| prox | 0 |
| scenario | CIL |
| ref_sequential | 0.1818 |
| epochs | 2 |
| train_min | 2.5 |
| peak_vram_gb | 2.1 |

</details>

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs. For the task sequence the loss curve is averaged over the 6 tasks position by position, because every new task starts with a high loss.

## Weights

Release v1.0: `cl_l2p_v2_model.pth` (0.3 MB), SHA-256 `4d9244fb21c011df38e33e37cdf5f58dbeeff9ed0ff5320193355e66922b2dfc`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_cl.py --model l2p --name cl_l2p_v2
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
