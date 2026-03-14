# CAPTCHA Solver

A CNN-based project for generating, preprocessing, training, and solving text CAPTCHA images.

## Project structure

```text
captcha_solver/
│
├── config.json                 # Project configuration (paths, CAPTCHA settings, training params)
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Container definition
├── docker-compose.yml          # Docker services for testing and development
│
├── run_prepare.py              # Generate CAPTCHA images and preprocess dataset
├── run_train.py                # Train the CNN model
├── solver.py                   # Solve a CAPTCHA image using a trained model
│
├── data/                       # Dataset storage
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

## Configuration

Hard-coded constants are specified in `config.json`.

The file stores:
- dataset paths,
- CAPTCHA size and character set,
- dataset split parameters,
- training hyperparameters.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Generate and preprocess CAPTCHA data

```bash
python run_prepare.py --num-images 1000 --captcha-length 5
```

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
python run_train.py --label-encoding sparse --epochs 3 --batch-size 32
```

### 4. Solve a CAPTCHA image

```bash
python solver.py --input data/raw/ABCDE.png --model-path models/model.keras --label-encoding sparse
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