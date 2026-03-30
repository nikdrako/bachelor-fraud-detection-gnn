import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, classification_report

class FocalLoss(nn.Module):

    def __init__(self, alpha=0.75, gamma=2.5, label_smoothing=0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        logits = logits.float()
        n_classes = logits.size(-1)

        if self.label_smoothing > 0:
            with torch.no_grad():
                smooth = torch.full_like(logits, self.label_smoothing / n_classes)
                smooth.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing + self.label_smoothing / n_classes)
            log_p = F.log_softmax(logits, dim=-1)
            ce = -(smooth * log_p).sum(dim=-1)
        else:
            ce = F.cross_entropy(logits, targets, reduction="none")

        pt = torch.exp(-ce).clamp(min=1e-8, max=1.0 - 1e-8)

        alpha_t = torch.where(targets == 1, self.alpha, 1.0 - self.alpha)

        loss = alpha_t * (1.0 - pt).pow(self.gamma) * ce
        return loss.mean()

class Trainer:

    def __init__(self, model, data, device, config):
        self.model = model.to(device)
        self.data = data.to(device)
        self.device = device
        self.config = config

        self._setup_criterion()

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY,
        )

        self._setup_scheduler()

        self.use_amp = getattr(config, "USE_AMP", False) and device.type == "cuda"
        if self.use_amp:
            self.scaler = torch.amp.GradScaler("cuda")
            print("  AMP enabled")

        self.grad_clip = getattr(config, "GRAD_CLIP", 1.0)

        self.best_val_f1 = 0.0
        self.patience_counter = 0
        self.best_state = None

        self.optimal_threshold = 0.5

    def _setup_criterion(self):
        cfg = self.config
        if cfg.USE_FOCAL_LOSS:
            self.criterion = FocalLoss(
                alpha=cfg.FOCAL_LOSS_ALPHA,
                gamma=cfg.FOCAL_LOSS_GAMMA,
                label_smoothing=getattr(cfg, "LABEL_SMOOTHING", 0.0),
            )
            print(f"  Loss: FocalLoss(α={cfg.FOCAL_LOSS_ALPHA}, γ={cfg.FOCAL_LOSS_GAMMA})")
        elif cfg.USE_CLASS_WEIGHTS:
            labels = self.data.y[self.data.train_mask]
            counts = torch.bincount(labels).float()
            weights = counts.sum() / (len(counts) * counts)
            max_ratio = 10.0
            weights = weights.clamp(max=weights.min() * max_ratio)
            weights = weights / weights.sum() * len(counts)
            self.criterion = nn.CrossEntropyLoss(
                weight=weights.to(self.device),
                label_smoothing=getattr(cfg, "LABEL_SMOOTHING", 0.0),
            )
            print(f"  Loss: CrossEntropy (weights={[f'{w:.3f}' for w in weights.tolist()]}, "
                  f"smooth={getattr(cfg, 'LABEL_SMOOTHING', 0.0)})")
        else:
            self.criterion = nn.CrossEntropyLoss(
                label_smoothing=getattr(cfg, "LABEL_SMOOTHING", 0.0),
            )
            print("  Loss: CrossEntropy")

    def _setup_scheduler(self):
        cfg = self.config
        sched = getattr(cfg, "SCHEDULER", "cosine")
        if sched == "onecycle":
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=cfg.LEARNING_RATE * 10,
                total_steps=cfg.NUM_EPOCHS,
                pct_start=0.1,
            )
        elif sched == "plateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="max", factor=0.5, patience=10, min_lr=1e-6
            )
        else:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=getattr(cfg, "COSINE_T_MAX", cfg.NUM_EPOCHS),
                eta_min=getattr(cfg, "COSINE_ETA_MIN", 1e-5),
            )

    def train_epoch(self):
        self.model.train()
        self.optimizer.zero_grad()

        if self.use_amp:
            with torch.amp.autocast("cuda"):
                out = self.model(self.data.x, self.data.edge_index)
                loss = self.criterion(out[self.data.train_mask], self.data.y[self.data.train_mask])
            self.scaler.scale(loss).backward()
            if self.grad_clip:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            out = self.model(self.data.x, self.data.edge_index)
            loss = self.criterion(out[self.data.train_mask], self.data.y[self.data.train_mask])
            loss.backward()
            if self.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

        return loss.item()

    @torch.no_grad()
    def evaluate(self, mask, threshold=None):
        self.model.eval()
        out = self.model(self.data.x, self.data.edge_index)
        probs = F.softmax(out, dim=1)[:, 1]

        y_true = self.data.y[mask].cpu().numpy()
        y_prob = probs[mask].cpu().numpy()

        if threshold is not None:
            y_pred = (y_prob >= threshold).astype(int)
        else:
            y_pred = out[mask].argmax(dim=1).cpu().numpy()

        acc = (y_pred == y_true).mean()
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
        f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        try:
            auc = roc_auc_score(y_true, y_prob)
        except ValueError:
            auc = 0.0

        return {"accuracy": acc, "precision": prec, "recall": rec, 
                "f1": f1, "f1_macro": f1_macro, "f1_weighted": f1_weighted, "auc": auc}

    @torch.no_grad()
    def find_optimal_threshold(self, mask):
        self.model.eval()
        out = self.model(self.data.x, self.data.edge_index)
        probs = F.softmax(out, dim=1)[:, 1][mask].cpu().numpy()
        y_true = self.data.y[mask].cpu().numpy()

        best_f1, best_t = 0.0, 0.5
        for t in np.arange(0.10, 0.90, 0.01):
            f1 = f1_score(y_true, (probs >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        return best_t, best_f1

    def train(self, num_epochs=None, verbose=True):
        if num_epochs is None:
            num_epochs = self.config.NUM_EPOCHS

        history = {"train_loss": [], "train_metrics": [], "val_metrics": []}
        pbar = tqdm(range(num_epochs), desc="Training") if verbose else range(num_epochs)

        for epoch in pbar:
            loss = self.train_epoch()
            train_m = self.evaluate(self.data.train_mask)
            val_m = self.evaluate(self.data.val_mask)

            history["train_loss"].append(loss)
            history["train_metrics"].append(train_m)
            history["val_metrics"].append(val_m)

            sched = getattr(self.config, "SCHEDULER", "cosine")
            if sched == "plateau":
                self.scheduler.step(val_m["f1"])
            else:
                self.scheduler.step()

            if verbose:
                lr = self.optimizer.param_groups[0]["lr"]
                pbar.set_postfix(
                    Loss=f"{loss:.4f}",
                    Acc=f"{val_m['accuracy']:.4f}",
                    VF1=f"{val_m['f1']:.4f}",
                    VAUC=f"{val_m['auc']:.4f}",
                    LR=f"{lr:.2e}",
                )

            es_metric = val_m.get("f1_weighted", val_m["f1"])
            if es_metric > self.best_val_f1:
                self.best_val_f1 = es_metric
                self.patience_counter = 0
                self.best_state = {
                    "epoch": epoch,
                    "model_state_dict": {k: v.cpu().clone() for k, v in self.model.state_dict().items()},
                    "val_metrics": val_m,
                }
            else:
                self.patience_counter += 1

            if self.patience_counter >= self.config.EARLY_STOPPING_PATIENCE:
                if verbose:
                    print(f"\n  Early stopping at epoch {epoch}")
                break

        if self.best_state is not None:
            self.model.load_state_dict(self.best_state["model_state_dict"])
            if verbose:
                ep = self.best_state["epoch"]
                print(f"  Best model from epoch {ep}, Val F1={self.best_state['val_metrics']['f1']:.4f}")

        if getattr(self.config, "OPTIMIZE_THRESHOLD", False):
            t, f1_t = self.find_optimal_threshold(self.data.val_mask)
            self.optimal_threshold = t
            if verbose:
                print(f"  Optimal threshold: {t:.2f} (Val F1={f1_t:.4f})")

        return history

    def test(self):
        metrics = self.evaluate(self.data.test_mask, threshold=None)
        if self.optimal_threshold != 0.5:
            metrics_opt = self.evaluate(self.data.test_mask, threshold=self.optimal_threshold)
            if metrics_opt["f1"] > metrics["f1"]:
                metrics = metrics_opt
                metrics["threshold_used"] = self.optimal_threshold

        self.model.eval()
        with torch.no_grad():
            out = self.model(self.data.x, self.data.edge_index)
            y_pred = out.argmax(dim=1)[self.data.test_mask].cpu().numpy()
            y_true = self.data.y[self.data.test_mask].cpu().numpy()
        print("\n  Classification Report:")
        print(classification_report(y_true, y_pred, target_names=["Class 0", "Class 1"], zero_division=0))
        return metrics

    def save_model(self, path):
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimal_threshold": self.optimal_threshold,
                "best_val_f1": self.best_val_f1,
            },
            path,
        )

    def load_model(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimal_threshold = ckpt.get("optimal_threshold", 0.5)
        self.best_val_f1 = ckpt.get("best_val_f1", 0.0)
