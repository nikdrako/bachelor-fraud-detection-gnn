import matplotlib
matplotlib.use('Agg')

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, 
    roc_curve, auc, precision_recall_curve
)
import pandas as pd
from pathlib import Path

def plot_training_history(history, save_path=None):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Training History', fontsize=16, fontweight='bold')
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    train_acc = [m['accuracy'] for m in history['train_metrics']]
    val_acc = [m['accuracy'] for m in history['val_metrics']]
    axes[0, 1].plot(epochs, train_acc, 'b-', label='Train')
    axes[0, 1].plot(epochs, val_acc, 'r-', label='Validation')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    train_f1 = [m['f1'] for m in history['train_metrics']]
    val_f1 = [m['f1'] for m in history['val_metrics']]
    axes[0, 2].plot(epochs, train_f1, 'b-', label='Train')
    axes[0, 2].plot(epochs, val_f1, 'r-', label='Validation')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('F1 Score')
    axes[0, 2].set_title('F1 Score')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    train_prec = [m['precision'] for m in history['train_metrics']]
    val_prec = [m['precision'] for m in history['val_metrics']]
    axes[1, 0].plot(epochs, train_prec, 'b-', label='Train')
    axes[1, 0].plot(epochs, val_prec, 'r-', label='Validation')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].set_title('Precision')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    train_rec = [m['recall'] for m in history['train_metrics']]
    val_rec = [m['recall'] for m in history['val_metrics']]
    axes[1, 1].plot(epochs, train_rec, 'b-', label='Train')
    axes[1, 1].plot(epochs, val_rec, 'r-', label='Validation')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Recall')
    axes[1, 1].set_title('Recall')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    train_auc = [m['auc'] for m in history['train_metrics']]
    val_auc = [m['auc'] for m in history['val_metrics']]
    axes[1, 2].plot(epochs, train_auc, 'b-', label='Train')
    axes[1, 2].plot(epochs, val_auc, 'r-', label='Validation')
    axes[1, 2].set_xlabel('Epoch')
    axes[1, 2].set_ylabel('AUC-ROC')
    axes[1, 2].set_title('AUC-ROC Score')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Збережено графік: {save_path}")
    
    plt.show()

def plot_confusion_matrix(model, data, mask, class_names=['Normal', 'Fraud'], 
                         device='cpu', save_path=None):
    model.eval()
    data = data.to(device)
    
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        pred = out.argmax(dim=1)
    
    y_true = data.y[mask].cpu().numpy()
    y_pred = pred[mask].cpu().numpy()
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            percentage = cm[i, j] / cm[i].sum() * 100
            plt.text(j + 0.5, i + 0.7, f'({percentage:.1f}%)', 
                    ha='center', va='center', fontsize=9, color='red')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Збережено матрицю помилок: {save_path}")
    
    plt.show()
    
    return cm

def plot_roc_curve(model, data, mask, device='cpu', save_path=None):
    model.eval()
    data = data.to(device)
    
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        probs = torch.softmax(out, dim=1)[:, 1]
    
    y_true = data.y[mask].cpu().numpy()
    y_probs = probs[mask].cpu().numpy()
    
    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Збережено ROC криву: {save_path}")
    
    plt.show()
    
    return roc_auc

def plot_precision_recall_curve(model, data, mask, device='cpu', save_path=None):
    model.eval()
    data = data.to(device)
    
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        probs = torch.softmax(out, dim=1)[:, 1]
    
    y_true = data.y[mask].cpu().numpy()
    y_probs = probs[mask].cpu().numpy()
    
    precision, recall, thresholds = precision_recall_curve(y_true, y_probs)
    pr_auc = auc(recall, precision)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, 'b-', linewidth=2, 
            label=f'PR curve (AUC = {pr_auc:.4f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    plt.legend(loc='lower left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Збережено PR криву: {save_path}")
    
    plt.show()
    
    return pr_auc

def print_classification_report(model, data, mask, class_names=['Normal', 'Fraud'], device='cpu'):
    model.eval()
    data = data.to(device)
    
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        pred = out.argmax(dim=1)
    
    y_true = data.y[mask].cpu().numpy()
    y_pred = pred[mask].cpu().numpy()
    
    print("\n" + "="*80)
    print("CLASSIFICATION REPORT")
    print("="*80)
    print(classification_report(y_true, y_pred, target_names=class_names))
    print("="*80)

def compare_models(results_dict, save_path=None):
    models = list(results_dict.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    
    fig, axes = plt.subplots(1, len(metrics), figsize=(20, 4))
    fig.suptitle('Model Comparison', fontsize=16, fontweight='bold')
    
    for idx, metric in enumerate(metrics):
        values = [results_dict[model][metric] for model in models]
        
        bars = axes[idx].bar(models, values, alpha=0.7, edgecolor='black')
        axes[idx].set_ylabel(metric.capitalize())
        axes[idx].set_title(metric.upper())
        axes[idx].set_ylim([0, 1])
        axes[idx].grid(True, alpha=0.3, axis='y')
        
        for bar, value in zip(bars, values):
            height = bar.get_height()
            axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                          f'{value:.4f}',
                          ha='center', va='bottom', fontsize=9)
        
        colors = plt.cm.RdYlGn([v for v in values])
        for bar, color in zip(bars, colors):
            bar.set_color(color)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Збережено порівняння моделей: {save_path}")
    
    plt.show()
    
    df = pd.DataFrame(results_dict).T
    print("\n" + "="*80)
    print("MODEL COMPARISON TABLE")
    print("="*80)
    print(df.to_string())
    print("="*80)
    
    return df

def save_results_to_csv(results_dict, filepath):
    df = pd.DataFrame(results_dict).T
    df.to_csv(filepath)
    print(f"Результати збережено в: {filepath}")
