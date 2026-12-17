# MCFWI

This repository contains the official implementation for the paper: **Mutually Calibrated FWI: Cross-Branch Gating for Velocity Inversion**.

## 1. Overview

Deep velocity structures can be difficult to constrain from seismic observations, and prediction errors in deep-learning full-waveform inversion (DL-FWI) reflect both observational limitations and how learned models use the available records.
To improve the use of recorded information, we propose a mutually calibrated FWI (MCFWI).
The method uses bidirectional channel and spatial gates with residual gains in (1, 2) to cross-modulate convolutional and window-attention features, followed by channel recalibration using global pooling.
Evaluations on OpenFWI and Marmousi II slices demonstrate competitive velocity accuracy and structural similarity.
Controlled ablations on CurveVelB, using the same loss function and three independent training runs per variant, show lower mean whole-model and deep-region errors for the full architecture than for the tested ablated variants. The deep region denotes the bottom third of each model. Frozen-weight perturbation tests reveal marked sensitivity to source-wavelet changes, trace removal, and strong additive noise.
Field evaluation on FAN-10000m reports normalized MAE of survey-trained predictions relative to a reference velocity model. The results suggest potential for rapid initial-velocity estimation. Input-window tests further highlight the sensitivity of prediction quality to the window-adaptation procedure.
<img width="941" height="620" alt="image" src="https://github.com/user-attachments/assets/651cb1fb-5d38-4347-aca0-f14e28b0ecfe" />


## 2. Requirements & Computational Needs

This codebase requires Python 3.8+ and the following packages. You can install all dependencies via:

```bash
pip install -r requirements.txt
```

### Computational Requirements
* **OS:** Windows
* **Hardware:** NVIDIA GPU with at least 24 GB VRAM (e.g., RTX 3090 or better)
* **Training Time:** Approximately 8.35 hours on a single GPU.


## 3. Data Availability & Reproducibility

The dataset used to produce the main results in this paper is the publicly available **OpenFWI** dataset. 

Due to the large size of the dataset (minimum 20GB), it is not included directly in this repository. You can download the required data from the official OpenFWI repository/website:
* **Download Link:** https://openfwi-lanl.github.io/

**Data Setup Instructions:**
1. Download the required dataset splits from the link above.
2. Extract and place the data files into the `datasets/` directory in this project's root folder.
3. Ensure the data format matches the structure expected by the dataloader (`datasets_reader.py`).

## 4. Usage Tutorial & Quick Start

### Training the Model

To train the MCFWI model, execute the following script from the root directory:

```bash
python model_train.py
```

### Testing & Evaluation

To evaluate a trained model and reproduce the evaluation metrics, run:

```bash
python model_test.py
```

## 5. License

This project is licensed under the terms of the MIT license. See the LICENSE file for more details.
