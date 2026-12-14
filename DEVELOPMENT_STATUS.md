# Tangerine / Anthracite · v1.0.0 MVP

200 MNIST inputs to PNG with 128 px resize, rotate and noise policy. 2.575 s including validation and disk writes (77.66 images/s). No output duplicates in this run. Seed 42, single CPU run.

| Softmax training | Test accuracy | Macro F1 | Noisy accuracy |
|---|---:|---:|---:|
| Clean | 84.8% | 0.8449 | 83.3% |
| Basic | 84.6% | 0.8431 | 83.9% |
| Selected | 83.7% | 0.8327 | 81.0% |

The selected policy performed worse. Single-run differences may be sampling noise. [Full measurements](evidence/report.json)

![Source](evidence/original.png) ![Output](evidence/after.png)

Tests cover mirror geometry, mask class preservation, clipping, MixUp and CutMix target arithmetic, all transform smoke checks, duplicate detection, split integrity, cancellation, batch export and COCO/YOLO reading. Limitations include square PNG output, no live continuous preview, no multi-worker queue, no mosaic or copy-paste, no automatic search, no group-aware split, no per-class policies, no RLE or multipart segmentation. Class caps may undersample a majority class. Variants are correlated. Keep masks and category IDs under review. Windows 10 not tested.
