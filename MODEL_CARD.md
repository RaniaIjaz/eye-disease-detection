# Enhanced Eye Disease CNN — Model Card

## Overview

This academic image-classification model distinguishes four retinal-image
classes: cataract, diabetic retinopathy, glaucoma, and normal. It is a custom
CNN rather than a pretrained transfer-learning model. The architecture uses
residual blocks, squeeze-and-excitation channel attention, batch normalization,
global average pooling, L2 regularization, and dropout.

The model is an academic prototype. It is not intended or validated for
clinical diagnosis.

## Dataset processing

- Images found in the source archive: 4,217
- Images retained after validation: 4,213
- Images excluded because identical content had conflicting labels: 4
- Split method: deterministic grouping by filename-derived patient identifier
- Paired files such as `1102_left.jpg` and `1102_right.jpg` remain in one split
- Exact duplicates cannot cross splits

| Split | Cataract | Diabetic retinopathy | Glaucoma | Normal | Total |
|---|---:|---:|---:|---:|---:|
| Train | 726 | 770 | 703 | 752 | 2,951 |
| Validation | 155 | 164 | 151 | 161 | 631 |
| Test | 155 | 164 | 151 | 161 | 631 |

## Training

- Input resolution: 192 × 192 RGB
- Maximum configured epochs: 40
- Epochs completed before early stopping: 28
- Best checkpoint selected by validation loss: epoch 21
- Optimizer: Adam
- Initial learning rate: 0.0003
- Trainable parameters: 931,004

## Held-out test results

All values below were computed from the saved best checkpoint on the 631-image
test split.

| Metric | Computed value |
|---|---:|
| Accuracy | 0.7543581616481775 |
| Balanced accuracy | 0.7548752538125402 |
| Macro precision | 0.7882869583099161 |
| Macro recall | 0.7548752538125402 |
| Macro F1 | 0.7553502811017124 |
| Weighted F1 | 0.7572704308087379 |
| Correct predictions | 476 |
| Incorrect predictions | 155 |

### Per-class results

| Class | Precision | Recall | F1 | ROC-AUC | PR-AUC | Support |
|---|---:|---:|---:|---:|---:|---:|
| Cataract | 0.9078014184397163 | 0.8258064516129032 | 0.8648648648648649 | 0.9787611818921117 | 0.9435993126016564 | 155 |
| Diabetic retinopathy | 0.967948717948718 | 0.9207317073170732 | 0.94375 | 0.9939416096516425 | 0.9859644654594364 | 164 |
| Glaucoma | 0.5150214592274678 | 0.7947019867549668 | 0.625 | 0.8721854304635762 | 0.6787608555882154 | 151 |
| Normal | 0.7623762376237624 | 0.4782608695652174 | 0.5877862595419847 | 0.8827672789744945 | 0.7312243293958922 | 161 |

## External test: APTOS 2019

The unchanged model was tested on the 3,662 labelled training images of the
public APTOS 2019 dataset, using the Hugging Face copy `bumbledeep/aptos`,
already resized to 224 × 224. Two APTOS images were removed by a
perceptual-hash duplicate check against the original dataset. The task was DR
versus not DR: `label_code` 1–4 counts as DR, and a prediction counts as DR only
when the top class is `diabetic_retinopathy`. Ranges are 95% bootstrap
intervals.

The supplied images are stretched (retina width/height about 0.75), so the main
result uses images resized to make the retina round again. The shape fit failed
on 513 images, 506 of them DR; these were left stretched.

| DR vs not DR | Internal test split | APTOS shape-corrected (main) | APTOS fit worked only | APTOS as supplied (stretched) |
|---|---:|---:|---:|---:|
| Images | 631 | 3,660 | 3,147 | 3,660 |
| Recall | 0.921 (0.877–0.962) | 0.463 (0.441–0.486) | 0.592 (0.567–0.619) | 0.089 (0.077–0.103) |
| Specificity | 0.989 (0.979–0.998) | 0.854 (0.837–0.869) | 0.853 (0.837–0.869) | 0.926 (0.913–0.937) |
| Precision | 0.968 (0.938–0.994) | 0.765 (0.740–0.791) | 0.752 (0.726–0.776) | 0.553 (0.500–0.609) |
| F1 | 0.944 (0.916–0.968) | 0.577 (0.556–0.599) | 0.663 (0.642–0.685) | 0.154 (0.134–0.175) |
| ROC-AUC | 0.994 (0.987–0.999) | 0.685 (0.668–0.702) | 0.751 (0.734–0.768) | 0.490 (0.470–0.510) |

DR detection is much weaker on this external data than on the internal test
split. Details, per-grade recall and limitations are in the README and in
`docs/results/external_aptos/`; reproduce with
`python evaluate_external_aptos.py --shape-corrected`.

## Measured artifact and inference information

- Saved model size: 11,437,821 bytes
- Total measured prediction time for 631 test images: 5.806460199994035 seconds
- Measured prediction time per image: 9.20199714737565 milliseconds
- Measurement device reported by TensorFlow: `/physical_device:CPU:0`

## Files

- Model: `models/best_eye_disease_cnn.keras`
- Class mapping: `models/class_names.json`
- Model summary: `models/model_summary.txt`
- Complete computed results: `docs/results/`
- External test results: `docs/results/external_aptos/`
- Reproducible pipeline: `train_eye_cnn.py`
- External test script: `evaluate_external_aptos.py`

## Limitations

- The patient grouping is inferred from the filename convention rather than a
  separately supplied clinical patient table.
- The model has been tested on one external public dataset (APTOS 2019). There,
  DR recall fell from 0.92 to 0.46 and ROC-AUC from 0.99 to 0.69 (shape-corrected
  images). The external images were already resized and stretched, and APTOS
  was graded only for DR. The model has not been tested on any other
  institution, device or population, or prospectively.
- Glaucoma precision and normal-class recall are materially lower than the
  corresponding cataract and diabetic-retinopathy scores.
- No demographic subgroup, device-shift, calibration, or prospective clinical
  evaluation was available.
- Predictions must not be used for diagnosis or treatment decisions.
