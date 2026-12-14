# TP06 — Transfer Learning with CNN Architectures

## Topic 4: Scene Recognition (Places365)

### 1. Project overview

This project investigates how convolutional neural networks (CNNs) and transfer learning can classify images into 365 scene categories, such as indoor rooms, buildings and natural environments. The objective is to compare training from scratch, feature extraction and partial fine-tuning under limited-data conditions, considering classification accuracy, generalization, model complexity and computational efficiency.

### 2. Dataset

We use the 256-pixel validation subset of Places365 as the source for our own balanced training, validation and test splits.

| Split | Images per class | Total images |
|---|---:|---:|
| Training | 40 | 14,600 |
| Validation | 10 | 3,650 |
| Testing | 10 | 3,650 |
| Unused | 40 | 14,600 |
| **Total** | **100** | **36,500** |

All experiments use the same non-overlapping splits and random seed (42). Training images receive random cropping, flipping, rotation, color jitter and random erasing. Validation and test images use deterministic preprocessing appropriate to each pretrained backbone.

### 3. Experimental methodology

| ID | Architecture | Training strategy |
|---|---|---|
| E1 | AlexNet | Train all layers from scratch |
| E2 | ResNet-50 | ImageNet pretrained backbone frozen; train classification head |
| E3 | ResNet-50 | Restore E2; fine-tune the last residual block and head |
| E4 | ConvNeXt-Tiny | ImageNet pretrained backbone frozen; train classification head |
| E5 | ConvNeXt-Tiny | Restore E4; fine-tune the last ConvNeXt block and head |

All models predict 365 classes. Training uses a batch size of 32, a maximum of 30 epochs per stage, label smoothing (0.1), weight decay (0.05), dropout (0.5 in the transfer-learning heads), early stopping (patience 5), and a learning-rate reduction scheduler. The best checkpoint in each experiment is selected using validation loss with a minimum improvement threshold of 0.001.

### 4. Experimental results

The following results are from the completed Google Colab experiments on an NVIDIA Tesla T4 GPU.

| ID | Best epoch | Val. loss | Val. accuracy | Test Top-1 | Test Top-5 | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| E1 | 11 | 4.7337 | 8.22% | 7.26% | 22.47% | 0.0590 |
| E2 | 19 | 2.6724 | 37.18% | 38.66% | 69.62% | 0.3738 |
| E3 | 9 | 2.6434 | 36.82% | 38.38% | 69.18% | 0.3721 |
| E4 | 13 | 2.5044 | 39.67% | 42.25% | 72.79% | 0.4117 |
| **E5** | **3** | **2.4629** | **39.97%** | **42.63%** | **73.21%** | **0.4156** |

| ID | Trainable parameters | Generalization gap (pp) | Cumulative training (min) | Inference (ms/image) |
|---|---:|---:|---:|---:|
| E1 | 58,499,245 | 6.99 | 24.67 | 0.3876 |
| E2 | 747,885 | 45.99 | 47.76 | 2.6765 |
| E3 | 5,210,477 | 50.17 | 76.48 | 2.8003 |
| E4 | 280,685 | 26.58 | 41.89 | 4.0566 |
| E5 | 5,043,821 | 29.47 | 61.81 | 4.2274 |

The generalization gap is training accuracy minus validation accuracy at the selected epoch. Cumulative training time includes the feature-extraction stage for fine-tuned models. Inference time is measured using batched inference (not single-image latency) and is hardware-dependent.

### 5. Discussion and key findings

- **Transfer learning:** All pretrained experiments substantially outperform AlexNet trained from scratch. E5 improves Top-1 test accuracy by 35.37 percentage points over E1. The comparison includes different architectures, so it does not isolate the effect of pretraining alone.
- **Feature extraction:** E4 achieves 42.25% Top-1 accuracy while training only about 1% of its parameters, making it an attractive parameter-efficient alternative.
- **Partial fine-tuning:** ResNet-50 reduces validation loss but loses 0.27 percentage points in Top-1 test accuracy. ConvNeXt-Tiny improves Top-1 accuracy by 0.38 percentage points, although its generalization gap increases.
- **Overfitting:** ResNet-50 fine-tuning has the largest generalization gap (50.17 pp). AlexNet's small gap is accompanied by low training and validation accuracy, suggesting underfitting rather than superior generalization.
- **Model selection:** E5 is selected using the lowest validation loss, not by optimizing on the test set. It also achieves the highest recorded test accuracy and Macro-F1.

### 6. Conclusion and limitations

ConvNeXt-Tiny with partial fine-tuning (E5) is the best-performing model under the experimental conditions, achieving 42.63% Top-1 and 73.21% Top-5 test accuracy. Feature extraction is also effective, particularly when training resources are limited.

The main limitations are the small training subset (40 images per class), 365 potentially similar categories, remaining overfitting, and the use of a single split and seed. Small fine-tuning gains are not evidence of statistical significance. Future work could investigate more training data, differential learning rates, stronger regularization and repeated experiments.

### 7. Project structure

```text
project/
├── TP6_Topic4_Scene_Recognition_V3_last.ipynb
├── config.py
├── dataset.py
├── models/                 # CNN architectures
├── utils/                  # Training, evaluation, checkpoints, visualization
├── data/                   # Places365 TAR archive and metadata
├── checkpoints/            # Full model checkpoints
├── results/                # Metrics, histories and predictions (CSV)
└── README.md
```

### 8. How to run

1. Place the complete project in Google Drive, including the dataset archive, metadata, checkpoints and results.
2. Open the notebook in Google Colab and select a GPU runtime if available.
3. Mount Google Drive and configure the project path in Part 0 to match your Drive folder.
4. Run dataset preparation (Part 1). The intended Drive-based loader reuses `data/val_256.tar` and extracts images only into temporary Colab storage (`/content/data`).
5. Use Parts 2–5 to restore and evaluate the existing trained models. Completed checkpoints allow training to be skipped.
6. Use Part 6 to compare results and Part 7 for the discussion and conclusion, if included in your notebook.

**Requirements:** Python, PyTorch, torchvision, NumPy, pandas, Matplotlib, scikit-learn, Pillow and tqdm. Existing saved outputs can be viewed without rerunning training. Preserve the original result CSVs before reevaluation, especially when using different hardware.
