"""The bidirectional LSTM of Shao et al. (2024), JMIR Med Inform 12:e56909, and its training loop.

Architecture: one bidirectional LSTM layer with 128 units per direction reads the 72 standardised glucose readings.
The final forward and backward states are concatenated with the context factors and passed to one dense softmax
layer. Initialisation follows Keras' LSTM and Dense defaults (Shao et al. used Keras): Glorot-uniform input and
output weights, orthogonal recurrent weights, forget-gate bias 1, other biases 0.

All readings sit in one tensor on the device, and each sample stores the index of its last input reading. A batch
gathers its windows by index, so millions of windows are never copied out.
"""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import time

import numpy as np  
import pandas as pd
import torch
from torch import nn

from . import settings
from .atomic import atomic_path

HIDDEN_UNITS = 128
CONTEXT_COLUMNS = ["female", "age", "hba1c"]
STANDARDISED_CONTEXT = ["age", "hba1c"]


def default_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    return device


@dataclass(frozen=True)
class TrainConfig:
    """Training settings. The defaults are the stabilised recipe; SHAO_PAPER is the paper's recipe."""
    learning_rate: float = 1e-3      # Keras RMSprop defaults: learning rate, rho, epsilon
    rmsprop_rho: float = 0.9
    rmsprop_epsilon: float = 1e-7
    batch_size: int = 64
    monitor: str = "val_loss"        # early stopping on "val_loss" or "val_accuracy"
    patience: int = 4
    clip_grad_norm: float | None = 1.0
    lr_reduce_factor: float | None = 0.3   # ReduceLROnPlateau on development loss
    lr_reduce_patience: int = 0
    min_learning_rate: float = 1e-5
    max_epochs: int = 100
    max_steps_per_epoch: int | None = None   # only for smoke tests
    seed: int | None = None          # None: the run's seed (cgmhypo.settings)


# Every field is set explicitly, so changing TrainConfig's defaults cannot change either recipe.
SHAO_PAPER = TrainConfig(
    learning_rate=1e-3, rmsprop_rho=0.9, rmsprop_epsilon=1e-7, batch_size=64,
    monitor="val_accuracy", patience=10, clip_grad_norm=None, lr_reduce_factor=None,
    lr_reduce_patience=0, min_learning_rate=1e-5, max_epochs=100, max_steps_per_epoch=None, seed=None,
)
STABILISED = TrainConfig(
    learning_rate=1e-3, rmsprop_rho=0.9, rmsprop_epsilon=1e-7, batch_size=64,
    monitor="val_loss", patience=4, clip_grad_norm=1.0, lr_reduce_factor=0.3,
    lr_reduce_patience=0, min_learning_rate=1e-5, max_epochs=100, max_steps_per_epoch=None, seed=None,
)


class WindowData:
    """Standardised readings, sample end indices and context factors on the device.

    Glucose is standardised with the mean and SD of the training participants' readings in segments long enough for
    one input window. Age and HbA1c are standardised with the training samples' mean and SD; sex is 1 for female.
    """

    def __init__(self, readings, ends, samples, train_mask, train_patients, history, device):
        train_readings = np.isin(readings.patient, train_patients) & (readings.segment_length >= history)
        self.glucose_mean, self.glucose_sd = readings.glucose[train_readings].mean(), readings.glucose[train_readings].std()
        train_context = samples.loc[train_mask, CONTEXT_COLUMNS]
        context_values = samples[CONTEXT_COLUMNS].to_numpy(np.float32, copy=True)   # pandas 3 returns read-only views
        for column in STANDARDISED_CONTEXT:
            i = CONTEXT_COLUMNS.index(column)
            context_values[:, i] = (context_values[:, i] - train_context[column].mean()) / train_context[column].std()

        self.device = device
        self.series = torch.from_numpy((readings.glucose - self.glucose_mean) / self.glucose_sd).float().to(device)
        self.ends = torch.from_numpy(np.asarray(ends).copy()).to(device)
        self.context = torch.from_numpy(context_values).to(device)
        self.offsets = torch.arange(-(history - 1), 1, device=device)

    def ids(self, rows):
        return torch.from_numpy(np.asarray(rows)).to(self.device)

    def labels(self, values):
        return torch.from_numpy(np.asarray(values).astype(np.int64)).to(self.device)

    def batch(self, sample_ids):
        windows = self.series[self.ends[sample_ids].unsqueeze(1) + self.offsets]
        return windows.unsqueeze(-1), self.context[sample_ids]


class ShaoBiLSTM(nn.Module):
    def __init__(self, n_context=len(CONTEXT_COLUMNS), hidden_units=HIDDEN_UNITS, n_classes=3):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden_units, batch_first=True, bidirectional=True)
        self.output = nn.Linear(2 * hidden_units + n_context, n_classes)
        for name, parameter in self.lstm.named_parameters():
            if name.startswith("weight_ih"):
                nn.init.xavier_uniform_(parameter)
            elif name.startswith("weight_hh"):
                nn.init.orthogonal_(parameter)
            else:
                nn.init.zeros_(parameter)
                if name.startswith("bias_ih"):
                    nn.init.ones_(parameter[hidden_units:2 * hidden_units])   # PyTorch gate order: input, forget, cell, output
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, windows, context_factors):
        _, (final_states, _) = self.lstm(windows)
        return self.output(torch.cat([final_states[0], final_states[1], context_factors], dim=1))


def predict_logits(model, data, sample_ids, batch_size=2048):   # larger batches slow cuDNN down on a 6 GB GPU
    model.eval()
    with torch.no_grad():
        return torch.cat([model(*data.batch(sample_ids[i:i + batch_size])) for i in range(0, len(sample_ids), batch_size)])


def predict_proba(model, data, sample_ids):
    return torch.softmax(predict_logits(model, data, sample_ids), dim=1).cpu().numpy()


def loss_and_accuracy(model, data, labels, sample_ids):
    logits = predict_logits(model, data, sample_ids)
    targets = labels[sample_ids]
    return nn.functional.cross_entropy(logits, targets).item(), (logits.argmax(dim=1) == targets).float().mean().item()


def train_one_epoch(model, optimizer, data, labels, train_ids, epoch, config, progress_every):
    """One pass over the training samples in a fresh random order. Gradient norms are logged before clipping."""
    model.train()
    torch.manual_seed(settings.seed(config.seed) + epoch)
    order = train_ids[torch.randperm(len(train_ids), device=data.device)]
    n_steps = -(-len(order) // config.batch_size)
    if config.max_steps_per_epoch:
        n_steps = min(n_steps, config.max_steps_per_epoch)
    totals = {name: torch.zeros((), device=data.device) for name in ["loss", "correct", "max_batch_loss", "grad_norm", "max_grad_norm", "clipped"]}
    started = time.time()
    for step in range(n_steps):
        ids = order[step * config.batch_size:(step + 1) * config.batch_size]
        logits = model(*data.batch(ids))
        loss = nn.functional.cross_entropy(logits, labels[ids])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None])
        if config.clip_grad_norm:
            nn.utils.clip_grads_with_norm_(model.parameters(), config.clip_grad_norm, grad_norm)
            totals["clipped"] += grad_norm > config.clip_grad_norm
        optimizer.step()
        totals["loss"] += loss.detach() * len(ids)
        totals["correct"] += (logits.argmax(dim=1) == labels[ids]).sum()
        totals["max_batch_loss"] = torch.maximum(totals["max_batch_loss"], loss.detach())
        totals["grad_norm"] += grad_norm
        totals["max_grad_norm"] = torch.maximum(totals["max_grad_norm"], grad_norm)
        if progress_every and (step + 1) % progress_every == 0:
            print(f"  step {step + 1:,}/{n_steps:,}, {time.time() - started:.0f} s", flush=True)
    n_seen = min(len(order), n_steps * config.batch_size)
    return {
        "train_loss": totals["loss"].item() / n_seen,
        "train_accuracy": totals["correct"].item() / n_seen,
        "train_max_batch_loss": totals["max_batch_loss"].item(),
        "grad_norm_mean": totals["grad_norm"].item() / n_steps,
        "grad_norm_max": totals["max_grad_norm"].item(),
        "clipped_fraction": totals["clipped"].item() / n_steps if config.clip_grad_norm else float("nan"),
    }


def train(run_dir, data, labels, train_ids, dev_ids, config, name=None, progress_every=10_000):
    """Train one model, or load it if `run_dir/model.pt` exists.

    The development set is evaluated after every epoch. Training stops when the monitored metric has not improved
    for `config.patience` epochs, and the best epoch's weights are kept. A checkpoint is saved after every epoch and
    training resumes from it if interrupted. Returns the model and the per-epoch history.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    name = name or run_dir.name
    model_path, history_path, checkpoint_path = run_dir / "model.pt", run_dir / "history.csv", run_dir / "checkpoint.pt"
    config = replace(config, seed=settings.seed(config.seed))   # record the resolved seed in config.csv
    torch.manual_seed(config.seed)
    model = ShaoBiLSTM(n_context=data.context.shape[1]).to(data.device)
    if model_path.exists():
        model.load_state_dict(torch.load(model_path, map_location=data.device))
        print(f"{name}: loaded {model_path}")
        return model, pd.read_csv(history_path)

    pd.Series(asdict(config)).to_csv(run_dir / "config.csv", header=["value"])
    optimizer = torch.optim.RMSprop(model.parameters(), lr=config.learning_rate, alpha=config.rmsprop_rho, eps=config.rmsprop_epsilon)
    scheduler = None
    if config.lr_reduce_factor:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=config.lr_reduce_factor, patience=config.lr_reduce_patience,
            threshold=0.0, min_lr=config.min_learning_rate,
        )
    state = {"epoch": 0, "wait": 0, "best_score": float("-inf"), "best_epoch": 0, "best_weights": None, "history": []}
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=data.device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
        state = checkpoint["state"]
        print(f"{name}: resuming after epoch {state['epoch']}")

    while state["epoch"] < config.max_epochs and state["wait"] < config.patience:
        epoch = state["epoch"] + 1
        started = time.time()
        learning_rate = optimizer.param_groups[0]["lr"]
        train_stats = train_one_epoch(model, optimizer, data, labels, train_ids, epoch, config, progress_every)
        val_loss, val_accuracy = loss_and_accuracy(model, data, labels, dev_ids)
        if scheduler is not None:
            scheduler.step(val_loss)
        score = val_accuracy if config.monitor == "val_accuracy" else -val_loss
        if score > state["best_score"]:
            state.update(best_score=score, best_epoch=epoch, wait=0,
                         best_weights={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        else:
            state["wait"] += 1
        state["history"].append({
            "epoch": epoch, "learning_rate": learning_rate, **train_stats,
            "val_loss": val_loss, "val_accuracy": val_accuracy, "seconds": time.time() - started,
        })
        state["epoch"] = epoch
        with atomic_path(checkpoint_path) as partial:
            torch.save({
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None, "state": state,
            }, partial)
        print(f"{name} epoch {epoch}: lr {learning_rate:.1e} | train loss {train_stats['train_loss']:.4f}, "
              f"largest gradient norm {train_stats['grad_norm_max']:.1f} | dev loss {val_loss:.4f}, acc {val_accuracy:.4f} | "
              f"{time.time() - started:.0f} s" + (" *" if state["best_epoch"] == epoch else ""), flush=True)

    model.load_state_dict(state["best_weights"])
    history = pd.DataFrame(state["history"]).assign(best=lambda h: h["epoch"] == state["best_epoch"])
    with atomic_path(history_path) as partial:
        history.to_csv(partial, index=False)
    with atomic_path(model_path) as partial:   # last: model.pt marks the run finished, so history.csv must exist
        torch.save(model.state_dict(), partial)
    checkpoint_path.unlink()
    return model, history


def training_summary(histories):
    """One row per run: epochs, best epoch, development metrics at the best epoch and training time.

    Runs trained before learning-rate and gradient logging was added have NaN in those columns.
    """
    return pd.DataFrame({
        name: {
            "epochs trained": len(history),
            "best epoch": int(history.loc[history["best"], "epoch"].iloc[0]),
            "dev loss at best epoch": history.loc[history["best"], "val_loss"].iloc[0],
            "dev accuracy at best epoch": history.loc[history["best"], "val_accuracy"].iloc[0],
            "final learning rate": history["learning_rate"].iloc[-1] if "learning_rate" in history else np.nan,
            "steps clipped, mean over epochs (%)": 100 * history["clipped_fraction"].mean() if "clipped_fraction" in history else np.nan,
            "training hours": history["seconds"].sum() / 3600,
        }
        for name, history in histories.items()
    }).T
