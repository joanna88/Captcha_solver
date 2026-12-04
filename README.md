# CAPTCHA Solver

A CNN-based project for generating, preprocessing, training, and solving text CAPTCHA images.

> **Disclaimer:** this is an educational project. The model is trained only on synthetic CAPTCHAs
> generated locally with the [`captcha`](https://pypi.org/project/captcha/) library and is not
> intended for use against real websites or services.

![Example CAPTCHA images](plots/example_images.png)

## Project structure

```text
Captcha_solver/
│
├── LICENSE                     # MIT license
├── config.json                 # Project configuration (paths, CAPTCHA settings, training params)
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Container definition
├── docker-compose.yml          # Docker services for testing and development
│
├── run_prepare.py              # Generate CAPTCHA images and preprocess dataset
├── run_train.py                # Train the CNN model
├── solver.py                   # Solve a CAPTCHA image using a trained model
│
├── data/                       # Generated dataset (not committed, see Usage)
│   ├── raw/                    # Generated CAPTCHA images
│   ├── processed/              # Preprocessed images
│   └── dataset/                # Final NumPy datasets used for training
│       ├── train/
│       ├── validate/
│       └── test/
│
├── models/                     # Saved trained models
├── plots/                      # Training and dataset visualizations
│
├── utils/                      # Core project modules
│   ├── __init__.py
│   ├── config.py               # Config loader
│   ├── create_dataset.py       # CAPTCHA generation utilities
│   ├── prepare_dataset.py      # Image preprocessing
│   ├── train_prepare.py        # Dataset encoding and splitting
│   ├── train_model.py          # CNN model definition and training
│   └── analyze_dataset.py      # Dataset analysis and visualization
│
└── tests/                      # Unit tests
    ├── conftest.py
    ├── test_create_dataset.py
    ├── test_prepare_dataset.py
    ├── test_train_prepare.py
    └── test_solver.py
```


## What the project does

1. Generates synthetic CAPTCHA images with uppercase letters and digits.
2. Preprocesses the generated images with OpenCV.
3. Encodes labels and creates train/validation/test NumPy datasets.
4. Trains a convolutional neural network in TensorFlow/Keras.
5. Solves a single CAPTCHA image with a trained model.

## Results

The committed model (`models/model.keras`) was trained on 10,000 generated CAPTCHAs, split
80/10/10 into train, validation and test sets. Training ran for 30 epochs, and the epoch with
the best validation accuracy was kept.

| Metric (1,000 test images) | Value |
|---|---|
| Per-character accuracy | 78.3% |
| Whole-CAPTCHA accuracy (all 5 characters correct) | 35.6% |

How the model got here:

| Version | Data | Model | Per character | Whole CAPTCHA |
|---|---|---|---|---|
| First attempt | 1,000 images | 2 conv layers, learning rate 0.01 | 16.4% | 0% |
| More data | 10,000 images | same, learning rate 0.001, early stopping | 66.6% | 18.7% |
| Current | 10,000 images | 3 conv blocks with batch normalization | 78.3% | 35.6% |

With 1,000 images the model memorized the training set: training accuracy reached about 90%
while validation stayed near 45%. More data fixed most of that, and a deeper CNN with a much
smaller dense layer (590k instead of 2.1M parameters) closed the remaining gap between
training and validation accuracy.

Possible next steps: more training data or augmentation, longer training, and a recurrent
layer with CTC loss so the model does not assume each character sits in a fixed fifth of the image.

| Training accuracy | Model architecture |
|---|---|
| ![Training and validation accuracy](plots/train_accuracy.png) | ![CNN architecture](models/model_cnn.png) |

## Configuration

Hard-coded constants are specified in `config.json`.

The file stores:
- dataset paths,
- CAPTCHA size and character set,
- dataset split parameters,
- training hyperparameters.

## Installation

Requires Python 3.11 (the version used in the Docker image).

```bash
pip install -r requirements.txt
```

## Usage

### 1. Generate and preprocess CAPTCHA data

```bash
python run_prepare.py --num-images 10000 --captcha-length 5
```

The `data/` folder is not committed to the repository, so start here after cloning.
If you leave out `--num-images`, the default from `config.json` (10,000 images) is used.

### 2. Build NumPy datasets

```bash
python -m utils.train_prepare --label-encoding sparse
```

or

```bash
python -m utils.train_prepare --label-encoding onehot
```

### 3. Train the model

```bash
python run_train.py --label-encoding sparse --epochs 30 --batch-size 32
```

### 4. Solve a CAPTCHA image

The trained model is included in `models/`, so this step works on any image generated in step 1.
Each file in `data/raw/` is named after its text, for example `0129Z.png`.

```bash
python solver.py --input data/raw/<CAPTCHA>.png --model-path models/model.keras --label-encoding sparse
```

## Docker

### Build and run tests

```bash
docker compose run --rm captcha-tests
```

### Open a shell in the container

```bash
docker compose run --rm captcha-app
```

## Tests

Simple tests are stored in `tests/` and can be executed with:

```bash
pytest -q
```