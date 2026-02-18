import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.dataset import VideoRiskDataset
from src.model import VideoRiskModel
from src.trainer import Trainer
import os

def main():
    parser = argparse.ArgumentParser(description="Train Video Risk Model")
    parser.add_argument('--config', type=str, default='configs/default.yaml', help='Path to config file')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Set seed
    torch.manual_seed(config['training'].get('seed', 42))

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Dataset
    train_dataset = VideoRiskDataset(
        csv_file=config['data']['train_csv'],
        root_dir=config['data']['root_dir'],
        clip_len=config['data']['clip_len'],
        frame_interval=config['data']['frame_interval'],
        img_size=config['data']['img_size'],
        split='train'
    )
    
    val_dataset = VideoRiskDataset(
        csv_file=config['data']['val_csv'],
        root_dir=config['data']['root_dir'],
        clip_len=config['data']['clip_len'],
        frame_interval=config['data']['frame_interval'],
        img_size=config['data']['img_size'],
        split='val'
    )

    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['data']['batch_size'], 
        shuffle=True, 
        num_workers=config['data']['num_workers'],
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config['data']['batch_size'], 
        shuffle=False, 
        num_workers=config['data']['num_workers'],
        pin_memory=True
    )

    # Model
    model = VideoRiskModel(
        pretrained=config['model']['pretrained'],
        num_classes=config['model']['num_classes'],
        dropout=config['model']['dropout']
    )
    model = model.to(device)

    # Optimizer & Loss
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=float(config['training']['lr']), 
        weight_decay=float(config['training']['weight_decay'])
    )
    
    # Binary Cross Entropy with Logits for binary classification/risk probability
    criterion = nn.BCEWithLogitsLoss()

    # Trainer
    trainer = Trainer(model, optimizer, criterion, device, config)
    
    print("Starting training...")
    trainer.fit(train_loader, val_loader)

if __name__ == '__main__':
    main()
