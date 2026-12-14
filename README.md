# CNN vs Vision Transformer for Music Emotion Recognition (DEAM)

Controlled comparison of ResNet-50, BiT (ResNetV2-50) and ViT-S/16 for static valence/arousal regression from mel-spectrograms on the DEAM dataset.

Code for the paper *"A Comparative Study of CNNs and Vision Transformers for Valence-Arousal Regression in Music Emotion Recognition"*.

## Task

Predict song-level valence and arousal (1-9 scale) from a 30-second audio clip, treated as a regression problem. Spectrograms are fed to image models as single-channel input.

## Data

- [DEAM](https://doi.org/10.1371/journal.pone.0173392) (MediaEval Database for Emotional Analysis in Music): 1802 songs with static valence/arousal annotations.
- Kaggle copy used: `imsparsh/deam-mediaeval-dataset-emotional-analysis-in-music`.
- The audio and the preprocessed array (`X.npy`) are not included in this repository.

## Method

**Preprocessing**
- 30 s clip starting at 15 s, 22050 Hz
- Mel-spectrogram: n_fft 2048, hop 512, 128 mel bins, dB scaled to [0, 1]
- Bilinear resize to 224x224

**Split** (by song, seed 42): 1261 train / 270 val / 271 test. Standardization with train statistics. SpecAugment (frequency and time masks) on training data only.

**Models** (`timm`, pretrained, 1 input channel, 2 outputs)

| Model | Pretraining | Params | LR |
|---|---|---|---|
| ResNet-50 (`a1_in1k`) | ImageNet-1k | 23.5 M | 1e-4 |
| ResNetV2-50 BiT (`resnetv2_50x1_bit.goog_in21k_ft_in1k`) | ImageNet-21k | 23.5 M | 1e-4 |
| ViT-S/16 (`augreg_in21k_ft_in1k`) | ImageNet-21k | 21.5 M | 5e-5 |

**Training:** AdamW (weight decay 0.05), cosine schedule, 30 epochs, batch size 32, MSE loss on labels scaled to [0, 1], mixed precision. The checkpoint with the lowest validation loss is evaluated on the test set. Seeds 42, 43, 44.

## Results

Test set, mean ± std over 3 seeds. RMSE is on the 1-9 scale.

| Model | RMSE valence | R² valence | RMSE arousal | R² arousal |
|---|---|---|---|---|
| Mean predictor | 1.183 | -0.002 | 1.275 | -0.002 |
| ResNet-50 | 1.009 ± 0.025 | 0.271 ± 0.037 | 1.074 ± 0.005 | 0.290 ± 0.007 |
| BiT ResNetV2-50 (IN-21k) | 0.931 ± 0.015 | 0.380 ± 0.019 | 0.983 ± 0.025 | 0.405 ± 0.030 |
| ViT-S/16 (IN-21k) | 0.890 ± 0.016 | 0.434 ± 0.021 | 0.937 ± 0.042 | 0.459 ± 0.048 |

Per-run numbers are in `results.csv`.

## Limitations

- Single train/val/test split, 3 seeds, no cross-validation
- Only a 30 s window of each 45 s excerpt is used
- Spectrograms are resized to 224x224
- Learning rates were not tuned per model
- Results are not directly comparable with other works that use different protocols

## Repository contents

- `deam-cnn-vs-vit.ipynb`: preprocessing, training and evaluation
- `results.csv`: metrics for every model and seed
- `meta.csv`: song IDs and static labels (1802 rows) with file paths
- `requirements.txt`

## Reproduce

1. Open the notebook in Kaggle and add the DEAM dataset above as input.
2. Enable a GPU (a T4 is enough).
3. Run the cells in order. Preprocessing takes about 6.5 minutes, each training run a few minutes.

The notebook uses `/kaggle/input/...` paths, so it is meant to run on Kaggle. Locally, change the paths in the first cells.

## References

- A. Aljanaki, Y.-H. Yang, M. Soleymani, "Developing a benchmark for emotional analysis of music," PLOS ONE 12(3), 2017.
- A. Dosovitskiy et al., "An image is worth 16x16 words," ICLR 2021.
- A. Kolesnikov et al., "Big Transfer (BiT)," ECCV 2020.
- R. Wightman, PyTorch Image Models (timm), 2019.
- B. McFee et al., "librosa: Audio and music signal analysis in Python," SciPy 2015.
