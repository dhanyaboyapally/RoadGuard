import torch
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

def calculate_metrics(y_true, y_pred):
    """
    Calculate AUROC and PR-AUC.
    y_true: numpy array of ground truth labels (0 or 1)
    y_pred: numpy array of predicted probabilities
    """
    try:
        auroc = roc_auc_score(y_true, y_pred)
        prauc = average_precision_score(y_true, y_pred)
    except ValueError:
        auroc = 0.5
        prauc = 0.0
        
    return {"auroc": auroc, "prauc": prauc}

def save_checkpoint(state, filename="checkpoint.pth"):
    torch.save(state, filename)

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
