# Road hazard detection and distance estimation

**Nethi Kushala Kumar** · ERIC Robotics machine-learning assignment · 30 November to 2 December 2026

I trained a camera detector for three hazards a ground robot should not drive into: **traffic cones, barriers and
stop signs**. It estimates how far away each one is from a single camera, and I then compressed it so it runs on a CPU.
The work covers transfer learning, training from scratch, knowledge distillation, structured and unstructured
pruning, and quantization from INT8 down to 2-bit weights. Every model was scored on the same 3,512 validation images
and timed on the same machine.

Everything ran on one desktop in about 48 hours: an RTX 3060 (12 GB), a six-core Ryzen 5 5500 and 32 GB of RAM.

![Detections with estimated distances on a nuImages validation frame](results/distance_demo/nu_val_001222.jpg)

## Results in brief

- **Best detector:** YOLO26m initialised from COCO, adapted on 20,000 BDD100K driving frames, then fine-tuned on my
  target set. It scores mAP50 0.829 and mAP50-95 0.574.
- **Pretraining matters more than size.** A COCO-initialised YOLO26n with 2.5M parameters beat a YOLO26m trained from
  random weights with 21.8M (mAP50-95 0.494 against 0.482). Both trained for 30 epochs; the nano took 1.3 hours
  instead of 3.4.
- **Pruning:** removing half of the individual weights and fine-tuning for 8 epochs kept mAP50-95 at 0.574. Removing
  30% of the channels cut compute from 75.0 to 43.7 GFLOPs and cost 2.5 points.
- **Quantization:** INT8 *weights* cost nothing (0.576 → 0.575), so most of the INT8 loss I measured appears to come
  from quantizing *activations*. It depends heavily on the toolkit: OpenVINO lost 2 points, ONNX Runtime 4.5 and
  TensorRT 6. Below 8 bits, INT4 weights collapse to 0.196 unless the first convolution and the head stay at 8 bits,
  which recovers 0.476. Three short epochs of quantization-aware training then lift the INT4 model to **0.563**,
  1.3 points below full precision, in 10.3 MB of packed weights instead of 40.7. 2-bit weights fail completely.
- **CPU deployment:** the 30%-pruned YOLO26m in OpenVINO INT8 runs in 44 ms per image against 158 ms for PyTorch FP32
  (3.6× faster). The file shrinks from 42 MB to 12.7 MB and mAP50-95 goes from 0.576 to 0.543. YOLO26n in INT8 runs in
  10.6 ms and fits in 3.2 MB.
- **FPS:** YOLO26m runs at 89 FPS end to end in TensorRT FP16 on the GPU, and the pruned INT8 model at 19 FPS on the
  CPU (6 FPS before compression). Full table under [Frames per second](#frames-per-second-on-cpu-and-gpu).
- **Distance:** each detection gets a range estimate with a ±1σ band, made by fusing two pinhole-camera estimates. No
  dataset I used has ground-truth range, so these are model-based estimates, not validated measurements.

The full benchmark is in [`results/benchmark/benchmark.md`](results/benchmark/benchmark.md), and
[`results/report.html`](results/report.html) has the interactive charts. The slides are in
[`results/slides/`](results/slides/).

## The data, and two decisions I had to make

| Role | Dataset | What I used |
|---|---|---|
| Driving-domain adaptation | BDD100K (2018 labels) | A fixed 20,000-image subset with its 10 road classes |
| Cones and barriers | nuImages front camera ([Hugging Face export](https://huggingface.co/datasets/mviola/nuImages-cam-front)) | `movable_object.trafficcone` and `movable_object.barrier`; 13,187 train and 3,249 val images |
| Stop signs | COCO 2017 | All 1,803 images that contain a stop sign, split 85/15 by image id |
| Stop signs inside nuImages | Pseudo-labels from a YOLO26l teacher, confidence ≥ 0.7 | 382 train and 112 val boxes, listed in `pseudo_labels.json` |

The validation set has 3,512 images with 5,507 cones, 5,834 barriers and 441 stop signs.

**I did not relabel BDD100K.** It has one broad `traffic sign` class and no cone or barrier class. Mapping
`traffic sign` to `stop_sign` would teach the model that every speed-limit and direction sign is a stop sign. I used
BDD100K only as an intermediate stage, so the backbone sees dashcam imagery before the final fine-tune.

**I pseudo-labelled stop signs in nuImages.** nuImages does not annotate stop signs, so every real stop sign in its
frames would otherwise be trained as background. My first pass at confidence 0.5 picked up Singapore no-entry signs
and the backs of signs, which I found by inspecting a sample. I raised the threshold to 0.7 and kept the audit image
in `results/figures/pseudo_label_stop_signs_sample.jpg`.

## Transfer learning

All runs used 640-px input, batch 16 and 30 epochs on the target set, except YOLO26l (batch 8,
stopped at epoch 24). Per-class columns are mAP50-95.

| Model and starting point | mAP50 | mAP50-95 | Cone | Barrier | Stop sign | Train time |
|---|---|---|---|---|---|---|
| YOLO26m, COCO → BDD100K (12 epochs) → target | **0.829** | **0.574** | 0.488 | 0.462 | 0.770 | 1.9 h + 3.5 h |
| YOLO26m, COCO → target | 0.825 | 0.568 | 0.483 | 0.457 | 0.765 | 3.7 h |
| YOLO26m, COCO, first 10 modules frozen | 0.803 | 0.549 | 0.420 | 0.439 | 0.787 | 2.4 h |
| YOLO26m, random initialisation | 0.750 | 0.482 | 0.424 | 0.367 | 0.653 | 3.4 h |
| YOLO26n, COCO → target | 0.751 | 0.494 | 0.389 | 0.376 | 0.719 | 1.3 h |
| YOLO26n distilled from the best YOLO26m | 0.748 | 0.486 | 0.390 | 0.377 | 0.690 | 2.2 h |
| YOLO26l, COCO → target, stopped at epoch 24 of ~35 | 0.809 | 0.550 | 0.471 | 0.436 | 0.743 | 4.2 h |

What I take from this:

- The BDD100K stage gave about half a point on every class. The gain is small and comes from a single run, so I would
  not claim it is significant without repeat runs at different seeds.
- Freezing the backbone hurt small objects most (cones fell from 0.488 to 0.420) but gave the best stop-sign score.
  That fits COCO already knowing stop signs well. Frozen features stay close to it, while cones at 30 m are a few
  pixels wide and need features adapted to this domain.
- The from-scratch model scored 0.101 after its first epoch and was still improving at epoch 30, so 30 epochs
  understates what it could reach. Under an equal budget, though, pretraining was worth more than an 8.7× larger model.
- YOLO26l, the brief's preferred size, does not beat YOLO26m here, but the comparison is not fair to it. It got the
  last GPU hours of the project, ran in Ultralytics' time-budget mode, and I stopped it at epoch 24 of roughly 35 to
  meet the deadline, before its learning rate had finished decaying. Even so, at epoch 24 it was about one point
  behind where YOLO26m (COCO start) stood at the same epoch (0.550 against 0.561), so I have no evidence that the
  larger model would have pulled ahead on this data. It is also slower: 4.64 ms against 4.40 ms for YOLO26m in
  TensorRT FP16, timed in the same session (see [Every model at a glance](#every-model-at-a-glance)).
- Distillation with Ultralytics' default settings did not help. The distilled nano finished 0.8 points below the
  plain one. I did not tune the distillation weight or train longer, so this is a result for the defaults, not a
  verdict on distillation.

## Compression

### Pruning

I pruned the best YOLO26m in two ways, then fine-tuned each with the normal training loop.

**Structured (channel) pruning** uses Torch-Pruning's dependency graph with L2 group-magnitude importance. It removes
whole channels, so the network really gets smaller. YOLO26's C3k2 and C2PSA blocks split one 1×1 convolution with
`chunk()`, and the pruner cannot follow channel indices across that split. `scripts/yolo_prune_modules.py` replaces
each split with two equivalent convolutions first; the largest output change I measured was 8.5e-4. I left the
detection head and attention blocks unpruned.

**Unstructured pruning** zeros the smallest-magnitude weights across all convolutions. During fine-tuning the mask is
re-applied after every optimiser step, so pruned weights stay at zero.

![Accuracy against sparsity before fine-tuning, and recovery during fine-tuning](results/figures/pruning.png)

| Variant | Params | GFLOPs | mAP50-95, no fine-tune | mAP50-95, fine-tuned | Fine-tune |
|---|---|---|---|---|---|
| YOLO26m baseline | 21.8 M | 75.0 | 0.576 | – | – |
| 50% of weights zeroed | 10.9 M non-zero | 75.0 | 0.536 | **0.574** | 8 epochs |
| 30% of channels removed | 13.6 M | 43.7 | 0.000 | 0.549 | 15 epochs |
| 50% of channels removed | 10.0 M | 31.6 | 0.000 | 0.527 | 15 epochs |

Before fine-tuning, the two methods behave very differently. Unstructured sparsity degrades gradually: 0.572 at 20%,
0.536 at 50%, then a collapse to 0.230 at 70% and 0.003 at 80%. Structured pruning drops to 0.088 at just 10% and to
zero from 20% on. A plausible cause is that removing channels breaks the batch-norm statistics of the layers that
follow, but I did not isolate this. Fine-tuning recovered most of the accuracy; the 30% model reached 0.410 after one
epoch and 0.549 after fifteen.

The trade-off is where the savings show up. Unstructured sparsity costs no accuracy, but a dense GPU still multiplies
the zeros, so latency does not change (13.8 ms against 13.6 ms in PyTorch). It only helps when compressed: the gzipped
checkpoint drops from 38.7 MB to 26.5 MB. Channel pruning removes compute, and TensorRT FP16 latency fell from 3.68 ms
to 3.00 ms.

### Quantization to INT8 with real runtimes

| Variant | Device | mAP50-95 | Latency, batch 1 | Size |
|---|---|---|---|---|
| YOLO26m, TensorRT FP16 | RTX 3060 | 0.576 | 3.68 ms | 44.5 MB |
| YOLO26m, TensorRT INT8 | RTX 3060 | 0.515 | 2.37 ms | 26.1 MB |
| 30% pruned, TensorRT FP16 | RTX 3060 | 0.552 | 3.00 ms | 28.5 MB |
| YOLO26m, PyTorch FP32 | Ryzen 5 5500 | 0.576 | 158 ms | 42.0 MB |
| YOLO26m, OpenVINO FP32 | Ryzen 5 5500 | 0.575 | 181 ms | 78.1 MB |
| YOLO26m, ONNX Runtime static INT8 | Ryzen 5 5500 | 0.530 | 256 ms | 21.0 MB |
| YOLO26m, OpenVINO INT8 (NNCF) | Ryzen 5 5500 | 0.556 | 72 ms | 20.5 MB |
| **30% pruned, OpenVINO INT8** | Ryzen 5 5500 | **0.543** | **44 ms** | 12.7 MB |
| YOLO26n, OpenVINO INT8 | Ryzen 5 5500 | 0.489 | 10.6 ms | 3.2 MB |

![CPU latency against accuracy for every export](results/figures/cpu_frontier.png)

Latency is the median model-inference time at batch 1. End-to-end time, which adds image preprocessing and box
decoding, is 7–10 ms higher on both devices and is listed in the full benchmark.

Two things surprised me. First, the same INT8 idea lost 2, 4.5 or 6 points depending on the toolkit. OpenVINO's NNCF
calibration kept the most accuracy; ONNX Runtime used min-max calibration and TensorRT used entropy calibration, and
both lost more. Second, in PyTorch every model from YOLO26n to YOLO26m took 12.5–14.3 ms on the GPU at batch 1. At that
batch size Python and kernel-launch overhead dominate, so on a GPU the export runtime matters more than the model size.

### Every model at a glance

| Model | Params | GFLOPs at 640 px | Weights, FP16 | mAP50-95 | GPU, PyTorch FP16 | GPU, TensorRT FP16 | CPU, PyTorch FP32 | Train time |
|---|---|---|---|---|---|---|---|---|
| YOLO26n | 2.5M | 6.0 | 5.2 MB | 0.494 | 12.5 ms | – | – | 1.3 h |
| YOLO26m, 30% channels pruned | 13.6M | 43.7 | 26.5 MB | 0.549 | 14.3 ms | 3.00 ms | – | +1.5 h fine-tune |
| YOLO26m, COCO → BDD100K → target | 21.8M | 75.0 | 42.0 MB | 0.574 | 13.6 ms | 3.68 ms | 158 ms | 1.9 h + 3.5 h |
| YOLO26l, stopped at epoch 24 | 26.2M | 93.5 | 50.6 MB | 0.550 | 20.8 ms | 4.64 ms | 203 ms | 4.2 h |
| YOLO26m, INT4 weights after QAT | 21.8M | 75.0 | 10.3 MB packed | 0.563 | not timed | not timed | not timed | +1.6 h QAT |

All latencies are the median model-inference time at batch 1 over the same 200 validation images, on an RTX 3060
and a Ryzen 5 5500. The INT4 row has no timings because no runtime on this machine executes INT4 convolutions; its size is
the packed 4-bit weights. The YOLO26l row was timed in a later session with the GPU otherwise idle. Re-timing YOLO26m in
that same session gave 14.5 ms in PyTorch and 4.40 ms in TensorRT, so the figures drift by up to 0.7 ms between
sessions. Against those same-session numbers, YOLO26l is 1.4× slower than YOLO26m in PyTorch and 1.05× slower in
TensorRT, with 1.25× the FLOPs. Its TensorRT FP16 engine scores 0.554, against 0.550 for the PyTorch checkpoint. The
YOLO26l weights size is for the checkpoint with the optimiser state removed; the raw file I stopped training on is
251 MB. The full rows, including end-to-end times, are in
[`results/benchmark/benchmark.md`](results/benchmark/benchmark.md) and
[`results/benchmark_large/benchmark.md`](results/benchmark_large/benchmark.md).

### Frames per second on CPU and GPU

The assignment asks for FPS on both devices, so here are the same measurements as frame rates. "Model only" is
1000 divided by the median inference time. "End to end" also includes image loading, letterboxing and box decoding,
which is what a robot's control loop would see from a single Python process at batch 1.

| Variant | Device | mAP50-95 | FPS, model only | FPS, end to end |
|---|---|---|---|---|
| YOLO26m, PyTorch FP16 | RTX 3060 | 0.574 | 73 | 47 |
| YOLO26m, TensorRT FP16 | RTX 3060 | 0.576 | 271 | 89 |
| YOLO26m, TensorRT INT8 | RTX 3060 | 0.515 | 423 | 100 |
| 30% pruned, TensorRT FP16 | RTX 3060 | 0.552 | 334 | 93 |
| YOLO26n, TensorRT INT8 | RTX 3060 | 0.475 | 410 | 98 |
| YOLO26l, PyTorch FP16 | RTX 3060 | 0.550 | 48 | 35 |
| YOLO26l, TensorRT FP16 | RTX 3060 | 0.554 | 216 | 79 |
| YOLO26m, PyTorch FP32 | Ryzen 5 5500 | 0.576 | 6 | 6 |
| YOLO26m, OpenVINO FP32 | Ryzen 5 5500 | 0.575 | 6 | 5 |
| YOLO26m, OpenVINO INT8 | Ryzen 5 5500 | 0.556 | 14 | 12 |
| 30% pruned, OpenVINO INT8 | Ryzen 5 5500 | 0.543 | 23 | 19 |
| YOLO26n, OpenVINO INT8 | Ryzen 5 5500 | 0.489 | 94 | 51 |
| YOLO26l, PyTorch FP32 | Ryzen 5 5500 | 0.550 | 5 | 5 |

On the GPU, TensorRT gives 3.7× the model-only frame rate of PyTorch for YOLO26m, but end-to-end rates level off near
90–100 FPS for YOLO26m and the smaller engines, because preprocessing and decoding on the CPU then take longer than
the network itself.
On the CPU the network dominates, so compression shows up directly: the 30%-pruned YOLO26m in OpenVINO INT8 runs at
19 FPS end to end against 6 FPS for PyTorch FP32, and YOLO26n INT8 reaches 51 FPS.

### How low can the weights go? INT8, INT4 and 2-bit

The INT8 runs above quantize weights and activations together, so I could not tell which part caused the loss. To
separate them, and to see how far the weights alone can be pushed, `scripts/quantize_lowbit.py` rounds every
convolution's weights to a signed b-bit grid with one scale per output channel. It picks each channel's clipping range
to minimise rounding error, keeps activations in floating point, and scores the result with the normal validator.
Batch-norm is folded into the convolutions first, as a deployment runtime would do. This is simulated quantization:
it measures accuracy and storage, not speed, because nothing on this machine runs INT4 or 2-bit convolutions
(INT4 kernels in bitsandbytes, torchao, TensorRT and OpenVINO target linear layers, the matrix multiplies that
dominate transformers such as ViTs and language models; YOLO26 is almost entirely convolutions). Every
row except the last is plain rounding of the trained weights; the last row is the quantization-aware model described
below.

| Weight bits | YOLO26m | YOLO26m, first conv and head at 8 bits | 30% pruned | 30% pruned, first conv and head at 8 bits | YOLO26n | Packed size, YOLO26m |
|---|---|---|---|---|---|---|
| 16 (reference) | 0.576 | – | 0.552 | – | 0.496 | 40.7 MB |
| 8 | 0.575 | – | 0.552 | – | 0.495 | 20.4 MB |
| 6 | 0.556 | – | – | – | – | 15.3 MB |
| 4 | 0.196 | **0.476** | 0.189 | **0.473** | 0.140 | 10.3 MB |
| 3 | 0.011 | 0.111 | – | – | – | 7.7 MB |
| 2 (ternary) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 5.2 MB |
| 4, after quantization-aware training (see below) | 0.336 | **0.563** | – | – | – | 10.3 MB |

![mAP50-95 against weight bit width](results/figures/lowbit.png)

What this shows:

- **8-bit weights are free** on all three models (at most 0.001 lost). The 2 to 6 points lost by the real INT8
  runtimes therefore most likely come from quantizing activations, which is where calibration quality matters. The
  runtimes' own weight schemes may differ from mine, so this experiment narrows the cause rather than proving it.
- **INT4 is the cliff.** With every layer at 4 bits, YOLO26m keeps only 0.196, and cones and barriers fall to about
  0.05 while stop signs hold 0.50. Keeping just the first convolution and the head's final prediction layers at 8 bits,
  under 0.1% of the weights, brings it back to 0.476. The 30%-pruned model behaves the same way and lands at 0.473 in
  6.2 MB of packed weights, against 40.7 MB for the unpruned model at 16 bits.
- **YOLO26n does not get the same rescue** (0.140 → 0.145). My guess is that its narrow layers have too few channels
  to absorb 4-bit rounding anywhere, but I have not tested that.
- **2-bit weights destroy every model**, with or without 8-bit edges, without retraining.

#### Quantization-aware training for INT4 weights

Post-training rounding leaves the network with weights it never saw during training. `scripts/qat.py` fine-tunes the
best YOLO26m with the 4-bit rounding in the loop: before each forward pass it swaps every convolution's weights for
their rounded copy (same grid as above, first conv and head at 8 bits), and before the optimiser step it puts the
full-precision weights back, so gradients computed at the rounded weights update the full-precision copy. This is the
straight-through estimator, wired into the standard Ultralytics trainer through a batch-start callback and an
`optimizer_step` override. I ran 3 epochs on a random 60% of the training images with AdamW at a learning rate of
2e-4, no warm-up and no validation during training, and scored the last checkpoint. It took 1.6 hours, most of it
sharing the GPU with the YOLO26l run.

| YOLO26m, INT4 weights, first conv and head at INT8 | mAP50-95 | Cone | Barrier | Stop sign |
|---|---|---|---|---|
| Full precision, for reference | 0.576 | 0.492 | 0.464 | 0.772 |
| Rounded after training | 0.476 | 0.390 | 0.368 | 0.670 |
| **After 3 epochs of quantization-aware training** | **0.563** | 0.476 | 0.450 | 0.762 |

Three things stand out. First, the fine-tuned network has stopped being a good full-precision model: with its weights
left unrounded it scores 0.419, because it has adapted to the 4-bit grid. Second, it only recovers when the layers
keep the bit widths it trained with; rounding the first conv and head to 4 bits as well gives 0.336. Third, the
comparison against 0.476 is not perfectly controlled, because the QAT model also got three extra epochs of training.
The first point argues against the extra epochs being the explanation: they made the full-precision model worse
(0.576 to 0.419), not better. I still did not run the matching full-precision fine-tune that would rule it out. As with the rest of this section, the numbers describe accuracy
and storage; I have no INT4 convolution kernel to time.

### Distillation

I used Ultralytics 8.4's built-in distillation (`distill_model=`), with the best YOLO26m as teacher and YOLO26n as
student, for 30 epochs. The student reached 0.486 against 0.494 for the same nano trained without a teacher. See the
note under transfer learning.

### Lightweight backbones

The assignment lists swapping to a lightweight backbone as a third option. What I tested is the smallest model in
the same family: YOLO26n is the YOLO26 design scaled down in depth and width, with 2.5M parameters and 6.0 GFLOPs
against 21.8M and 75.0 for YOLO26m. Starting from its COCO weights it reached 0.494 mAP50-95 (0.574 for YOLO26m), and
in OpenVINO INT8 it runs at 10.6 ms per image on the CPU, 51 FPS end to end. Distilling YOLO26m into it did not help
with default settings.

I did not build a detector around a custom mobile backbone such as MobileNetV3, EfficientNet-Lite or GhostNet.
Ultralytics can load one through a model YAML, but no COCO-trained detector exists for that combination, so the neck
and head would start from random weights. My from-scratch run shows what that costs on this data: a YOLO26m without
pretraining finished 8.6 points below the COCO-initialised one after the same 30 epochs. A custom backbone would
therefore need a longer schedule than I had, and to be worth it would have to beat YOLO26n's 0.489 at 10.6 ms in
OpenVINO INT8 on this CPU. That comparison is the experiment I would run next on the backbone side.

## Distance estimation

`scripts/distance.py` gives every detection two range estimates from a pinhole camera model and fuses them:

```text
known height:  Z = fy · H_real / h_pixels
ground plane:  Z = fy · h_camera / (y_bottom − cy)     (cones and barriers only; stop signs stand on posts)
```

Each estimate carries a propagated 1σ error. I assumed ±2 px on box edges, ±15% on object height, ±10 px on the
horizon row and ±0.1 m on camera height. The two estimates are combined by inverse-variance weighting. Near objects
therefore lean on the ground-plane estimate, whose error grows with range, and far objects lean on the known-height
estimate.

**Calibration.** `configs/camera_nuscenes_front.yaml` holds the nominal nuScenes front-camera intrinsics and mounting
height. I did not have measured object heights, so cone (0.90 m) and barrier (1.12 m) heights are the medians implied
by about 28,000 labelled boxes under that same calibration (`scripts/calibrate_heights.py`). They are consistent with
the camera model but not independently measured. The stop-sign height is the 0.75 m sign face. None of the 100,000
BDD100K label files carries camera intrinsics, so I did not use BDD100K for distance.

Each box is labelled in the form the assignment asks for, for example `Cone, 15.1m +/-1.3`. In crowded frames the
labels of far objects that would overlap a nearer label are skipped; every detection, labelled or not, is written to
`results/distance_demo/distances.csv`.

**Limits.** No dataset here has ground-truth range, so I cannot report a distance error. The method also assumes flat
ground and a level camera; a pitching robot moves the horizon row and biases the ground-plane estimate. For a
different camera, fill in `configs/camera_template.yaml` from a checkerboard calibration before trusting the numbers.

```powershell
python scripts/distance.py --weights runs/target/m_bdd/weights/best.pt --source <image|folder|list.txt> `
    --camera configs/camera_nuscenes_front.yaml --out results/distance_demo --device cpu
```

## Running it on a robot

`scripts/run_robot.py` reads a camera, video, image folder or list. It prints one JSON line per frame with the nearest
hazard first, and loads any exported variant (`.pt`, TensorRT `.engine`, `.onnx` or an OpenVINO folder).

```powershell
python scripts/run_robot.py --weights runs/target/m_bdd/weights/best.pt --source 0 --show
# output format, one line per frame (values illustrative):
# {"frame": 12, "t_ms": ..., "hazards": [{"cls": "traffic_cone", "conf": ..., "z_m": ..., "sigma_m": ..., "x_m": ...}]}
```

## Reproducing the work

### Environment

Python 3.9.13, PyTorch 2.6.0 with CUDA 11.8, Ultralytics 8.4.222, Torch-Pruning 1.6, ONNX Runtime 1.19, OpenVINO
2025.3 with NNCF 2.18, and TensorRT 10.13 (cu11), on Windows 11.

```powershell
py -3.9 -m venv .venv
.venv\Scripts\python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
.venv\Scripts\python -m pip install -c constraints.txt --extra-index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
.venv\Scripts\python -m pip install -c constraints.txt --extra-index-url https://pypi.nvidia.com tensorrt-cu11==10.13.0.35
```

`constraints.txt` pins the CUDA build of PyTorch; without it, some dependencies pull in a CPU-only build.

### Data

```powershell
python scripts/prepare_bdd100k.py --extract          # archives in data/raw/ -> data/processed/bdd100k_yolo
python scripts/inspect_bdd100k_camera.py             # confirms BDD100K labels carry no intrinsics
python scripts/prepare_target.py                      # nuImages parquet + COCO -> data/processed/target_yolo
python scripts/pseudo_label_stop_signs.py --teacher weights/yolo26l.pt
python scripts/calibrate_heights.py --labels data/processed/target_yolo/labels/train --write-camera
```

### Training, compression and benchmarks

```bash
bash scripts/run_pipeline.sh      # all training runs (about 18 h on an RTX 3060)
bash scripts/run_phase2.sh        # pruning, exports, distillation, benchmarks, report
bash scripts/run_large.sh         # YOLO26l on whatever time remains before STOP_AT
python scripts/quantize_lowbit.py --weights runs/target/m_bdd/weights/best.pt --name base \
    --data data/processed/target_yolo/data.yaml --bits 8 6 4 3 2 --mixed 4 3 2
python scripts/qat.py --weights runs/target/m_bdd/weights/best.pt --data data/processed/target_yolo/data.yaml \
    --bits 4 --keep-edges --epochs 3 --fraction 0.6 --name base_w4_mixed
python scripts/quantize_lowbit.py --weights runs/qat/base_w4_mixed/weights/last.pt --name qat \
    --data data/processed/target_yolo/data.yaml --bits 4 --mixed 4
python scripts/make_figures.py
```

Each queue skips jobs whose outputs already exist, so an interrupted run resumes where it stopped.
`run_large.sh` uses Ultralytics' `time` mode, which fits the learning-rate schedule to the hours available.

Pruned checkpoints pickle the replacement modules from `yolo_prune_modules.py`. To load them, put `scripts/` on
`sys.path`; every script in this repository already does.

### Repository layout

| Path | Contents |
|---|---|
| `scripts/train_detector.py` | Training for every transfer-learning and distillation run |
| `scripts/prune.py`, `scripts/yolo_prune_modules.py` | Sensitivity sweep, structured and unstructured pruning with fine-tuning |
| `scripts/quantize_export.py` | ONNX, ONNX Runtime INT8, OpenVINO FP32/INT8 and TensorRT FP16/INT8 exports |
| `scripts/quantize_lowbit.py` | Simulated INT8 to 2-bit weight quantization sweep |
| `scripts/qat.py` | Quantization-aware fine-tuning for low-bit weights (straight-through estimator) |
| `scripts/benchmark.py` | mAP, size, gzip size, parameters, GFLOPs and batch-1 latency |
| `scripts/distance.py`, `scripts/run_robot.py` | Range estimation and the robot-facing JSON loop |
| `scripts/make_report.py`, `scripts/make_figures.py` | The HTML report and README figures |
| `configs/` | Camera calibration files |
| `results/` | Benchmarks, figures, distance demo images, report and slides |

Datasets, checkpoints and training runs are too large for Git and are not included.

## Limitations and what I would do next

- **One seed per run.** Differences under about one point (for example, BDD100K against COCO-only) may be noise.
- **Distance is unvalidated.** The next step is to record a few hundred frames with a tape-measured cone at known
  ranges and report the error against range.
- **Low-bit quantization is simulated.** I measured the accuracy of INT4 and 2-bit weights, but nothing on this
  machine runs INT4 convolutions, so there is no latency number for them. Quantization-aware training brought INT4
  to within 1.3 points of full precision; trying it at 3 and 2 bits, and quantizing activations during training too,
  are the next experiments.
- **Barriers are the weakest class** (0.462). The nuImages label covers jersey barriers, fences and plastic walls under
  one name, which probably limits recall more than the model does.
- **The stop-sign test set is mostly COCO.** Only 112 validation boxes come from road scenes, so the stop-sign score
  says more about general photographs than about a robot's view.
- **I did not attempt the optional extras** (stereo disparity, a bird's-eye homography, optical-flow tracking). The
  ground-plane distance model already contains the camera geometry a bird's-eye warp would need, so that is the one I
  would add first.

## Licences

BDD100K (BSD-3 terms), nuImages (CC BY-NC-SA 4.0, Motional terms), COCO (CC BY 4.0 annotations; images under their
Flickr terms) and Ultralytics (AGPL-3.0). Because the models were trained on nuImages, they are for non-commercial
demonstration only.

## Contact

- **Name:** Nethi Kushala Kumar
- **Phone:** 9900760163
- **Email:** nethi.kushaal@gmail.com
- **GitHub:** [not-good-keeper](https://github.com/not-good-keeper)
