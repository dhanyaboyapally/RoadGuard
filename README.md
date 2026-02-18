# Spatiotemporal Video Risk Modeling Prototype

# Spatiotemporal Video Risk Modeling Prototype

This project implements a deep learning-based video risk assessment system designed for driving scenarios. It processes video clips to predict risk scores (probability of accident or near-miss) using spatiotemporal features extracted by a 3D ResNet backbone.

## Key Features
- **Spatiotemporal Modeling**: Utilizes 3D CNNs (`r3d_18`) to capture both spatial visual features and temporal motion patterns.
- **Custom Data Pipeline**: Efficient `VideoRiskDataset` with dynamic clip sampling, resizing, and normalization.
- **Robust Training Loop**: Implemented with PyTorch mixed precision (AMP) for speed, TensorBoard logging, and checkpointing.
- **Inference & Visualization**: Generates frame-by-frame risk timelines and overlays risk scores on output videos for interpretability.
- **Evaluation**: Comprehensive error analysis (False Positives/Negatives) to understand model behavior under different conditions (e.g., lighting, speed).


## Project Structure

```
RoadGuard/
├── configs/          # Configuration files
├── src/              # Source code
│   ├── dataset.py    # Video dataset loading
│   ├── model.py      # VideoRiskModel architecture
│   ├── trainer.py    # Training loop
│   └── utils.py      # Metrics and helpers
├── scripts/          # Executable scripts
│   ├── train.py      # Training entry point
│   └── inference.py  # Video inference & annotation
├── notebooks/        # Analysis
│   └── evaluation.ipynb
├── requirements.txt
└── README.md
```

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Data Preparation**:
    Create a `data/` directory and add your videos.
    Create `data/train.csv` and `data/val.csv` with the following columns:
    - `video_path`: Relative path to the video file (from `data/videos` root).
    - `label`: Risk label (0 or 1, or continuous score).

    Example CSV row:
    ```
    video_path,label
    clip_001.mp4,1
    clip_002.mp4,0
    ```

## Training

To train the model, run:

```bash
python scripts/train.py --config configs/default.yaml
```

Checkpoints will be saved in `checkpoints/` and logs in `logs/` (viewable with TensorBoard).

```bash
tensorboard --logdir logs
```

## Inference

To run inference on a single video and generate an annotated output:

```bash
python scripts/inference.py \
    --video_path data/videos/test_clip.mp4 \
    --checkpoint checkpoints/best_model.pth \
    --output_path results/output_clip.mp4
```

This will produce:
- `results/output_clip.mp4`: Video with risk score overlay.
- `results/output_clip_risk.npy`: Numpy array of frame-wise risk scores.

## Evaluation

Open `notebooks/evaluation.ipynb` in Jupyter Lab/Notebook to run error analysis on the validation set.
