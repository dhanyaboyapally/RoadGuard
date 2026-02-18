import torch
import torch.nn as nn
from tqdm import tqdm
from src.utils import AverageMeter, calculate_metrics, save_checkpoint
import os
from torch.utils.tensorboard import SummaryWriter

class Trainer:
    def __init__(self, model, optimizer, criterion, device, config):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.config = config
        self.scaler = torch.cuda.amp.GradScaler()
        self.writer = SummaryWriter(log_dir=config['training'].get('log_dir', 'logs'))
        self.best_metric = 0.0

    def train_epoch(self, loader, epoch):
        self.model.train()
        losses = AverageMeter()
        
        pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]")
        all_preds = []
        all_targets = []

        for i, (videos, labels) in enumerate(pbar):
            videos = videos.to(self.device)
            labels = labels.to(self.device).view(-1, 1) # Ensure (B, 1)

            self.optimizer.zero_grad()
            
            with torch.cuda.amp.autocast():
                outputs = self.model(videos)
                loss = self.criterion(outputs, labels)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            losses.update(loss.item(), videos.size(0))
            
            # Collect predictions for metrics (optional for training, but good for debugging)
            probs = torch.sigmoid(outputs).detach().cpu().numpy()
            all_preds.extend(probs)
            all_targets.extend(labels.cpu().numpy())

            pbar.set_postfix(loss=losses.avg)
            
            if i % self.config['training']['log_every'] == 0:
                step = epoch * len(loader) + i
                self.writer.add_scalar('Train/Loss', loss.item(), step)

        metrics = calculate_metrics(all_targets, all_preds)
        self.writer.add_scalar('Train/AUROC', metrics['auroc'], epoch)
        return losses.avg, metrics

    def validate(self, loader, epoch):
        self.model.eval()
        losses = AverageMeter()
        all_preds = []
        all_targets = []
        
        pbar = tqdm(loader, desc=f"Epoch {epoch} [Val]")
        
        with torch.no_grad():
            for i, (videos, labels) in enumerate(pbar):
                videos = videos.to(self.device)
                labels = labels.to(self.device).view(-1, 1)

                outputs = self.model(videos)
                loss = self.criterion(outputs, labels)

                losses.update(loss.item(), videos.size(0))
                
                probs = torch.sigmoid(outputs).cpu().numpy()
                all_preds.extend(probs)
                all_targets.extend(labels.cpu().numpy())

        metrics = calculate_metrics(all_targets, all_preds)
        print(f"Validation Epoch {epoch}: Loss {losses.avg:.4f}, AUROC {metrics['auroc']:.4f}")
        
        self.writer.add_scalar('Val/Loss', losses.avg, epoch)
        self.writer.add_scalar('Val/AUROC', metrics['auroc'], epoch)
        
        return losses.avg, metrics

    def fit(self, train_loader, val_loader):
        epochs = self.config['training']['epochs']
        save_dir = self.config['training']['save_dir']
        os.makedirs(save_dir, exist_ok=True)
        
        for epoch in range(1, epochs + 1):
            train_loss, train_metrics = self.train_epoch(train_loader, epoch)
            
            if epoch % self.config['training']['val_every'] == 0:
                val_loss, val_metrics = self.validate(val_loader, epoch)
                
                # Save best model
                if val_metrics['auroc'] > self.best_metric:
                    self.best_metric = val_metrics['auroc']
                    save_checkpoint({
                        'epoch': epoch,
                        'state_dict': self.model.state_dict(),
                        'optimizer': self.optimizer.state_dict(),
                        'best_metric': self.best_metric,
                        'config': self.config
                    }, filename=os.path.join(save_dir, 'best_model.pth'))
            
            # Save latest checkpoint
            save_checkpoint({
                'epoch': epoch,
                'state_dict': self.model.state_dict(),
                'optimizer': self.optimizer.state_dict(),
            }, filename=os.path.join(save_dir, 'latest_checkpoint.pth'))
            
        self.writer.close()
