import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
import torch.distributions as D
import torch.nn as nn
import torch.nn.functional as F
import torch.onnx
from matplotlib.figure import Figure
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm


class MDNRNN(nn.Module):
    """
    Mixture Density Network + LSTM (Memory Model) with Residual Latent Transitions.

    Predicts K diagonal Gaussian distributions for the next latent state z_{t+1}
    via residual learning: mu_k(z_t, a_t, h_t) = z_t + delta_mu_k(z_t, a_t, h_t).
    """

    def __init__(
        self,
        z_dim: int = 32,
        action_dim: int = 2,
        hidden_dim: int = 256,
        n_gaussians: int = 5,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.n_gaussians = n_gaussians

        # 1. Temporal Backbone (LSTM)
        self.rnn = nn.LSTM(
            input_size=z_dim + action_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        # 2. Mixture Density Network (MDN) Projection Heads
        self.fc_pi = nn.Linear(hidden_dim, n_gaussians)
        self.fc_mu = nn.Linear(hidden_dim, n_gaussians * z_dim)
        self.fc_sigma = nn.Linear(hidden_dim, n_gaussians * z_dim)

    def forward(
        self,
        z: torch.Tensor,
        action: torch.Tensor,
        hidden: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # z shape:      (Batch, SeqLen, z_dim)
        # action shape: (Batch, SeqLen, action_dim)
        rnn_input = torch.cat([z, action], dim=-1)
        out, next_hidden = self.rnn(rnn_input, hidden)

        raw_pi = self.fc_pi(out)
        raw_mu = self.fc_mu(out)
        raw_sigma = self.fc_sigma(out)

        # Reshape to (Batch, SeqLen, n_gaussians, z_dim)
        delta_mu = raw_mu.view(-1, out.size(1), self.n_gaussians, self.z_dim)
        sigma = raw_sigma.view(-1, out.size(1), self.n_gaussians, self.z_dim)

        # Residual connection: predict delta_z and add to current z_t.
        # Keeps absolute z_{t+1} interface intact for loss, rollouts, and ONNX export.
        mu = z.unsqueeze(2) + delta_mu

        pi = F.softmax(raw_pi, dim=-1)
        # Clamp log-sigma slightly before exp() for numerical stability in closed-loop rollouts
        sigma = torch.exp(torch.clamp(sigma, min=-7.0, max=2.0))

        return pi, mu, sigma, next_hidden


class RNNDataset(Dataset):
    """
    Constructs time-shifted sequences (z_t, a_t) -> z_{t+1} from pre-encoded .npz rollouts.

    Supports symmetric time-reversal augmentation (`augment_reverse=True`) so the memory
    model learns both clockwise and counter-clockwise dynamics without re-collecting data.
    """

    def __init__(
        self,
        latent_dir: str,
        seq_len: int = 64,
        augment_reverse: bool = True,
        files: list[Path] | None = None,
    ) -> None:
        self.files = files if files is not None else sorted(Path(latent_dir).glob("*.npz"))
        self.seq_len = seq_len
        self.augment_reverse = augment_reverse
        self.z_windows: list[np.ndarray] = []
        self.action_windows: list[np.ndarray] = []

        print(f"Loading {len(self.files)} latent episodes into memory...")
        for f in tqdm(self.files):
            with np.load(f) as data:
                z: np.ndarray = data["z"]  # Shape: (Frames, z_dim)
                actions: np.ndarray = data["actions"]  # Shape: (Frames, action_dim)

            # Store windows of length `seq_len + 1` so both forward and reversed
            # transitions (z_t, a_t) -> z_{t+1} can be sliced on the fly
            for i in range(0, len(z) - seq_len):
                self.z_windows.append(z[i : i + seq_len + 1])
                self.action_windows.append(actions[i : i + seq_len])

        print(
            f"RNNDataset ready: {len(self.z_windows)} sequences "
            f"(SeqLen={seq_len}, TimeReversal={augment_reverse})."
        )

    def __len__(self) -> int:
        return len(self.z_windows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        z_win = self.z_windows[idx]  # (seq_len + 1, z_dim)
        a_win = self.action_windows[idx]  # (seq_len, action_dim)

        if self.augment_reverse and np.random.rand() < 0.5:
            # Reverse temporal order and invert control signs (steer, accel)
            z_rev = z_win[::-1].copy()
            a_rev = -a_win[::-1].copy()
            z_input = z_rev[:-1]
            z_target = z_rev[1:]
            a_input = a_rev
        else:
            z_input = z_win[:-1]
            z_target = z_win[1:]
            a_input = a_win

        combined_input = np.concatenate([z_input, a_input], axis=-1)
        return (
            torch.tensor(combined_input, dtype=torch.float32),
            torch.tensor(z_target, dtype=torch.float32),
        )


def mdn_loss_function(
    pi: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    target_z: torch.Tensor,
) -> torch.Tensor:
    """
    Computes the Negative Log-Likelihood (NLL) under a K-component diagonal Gaussian Mixture Model.
    """
    target_z_expanded = target_z.unsqueeze(2)
    normal_dist = D.Normal(mu, sigma)
    log_prob = normal_dist.log_prob(target_z_expanded)
    log_prob = torch.sum(log_prob, dim=3)

    log_pi = torch.log(pi + 1e-8)
    weighted_log_prob = log_pi + log_prob
    log_sum = torch.logsumexp(weighted_log_prob, dim=2)

    return -torch.mean(log_sum)


def _sample_step_batch(
    pi: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
) -> torch.Tensor:
    """
    Vectorized batch sampling of z_{t+1} for a single time step
    (Batch, 1, K, z_dim) -> (Batch, 1, z_dim).
    Used during Scheduled Sampling to feed predicted states back into the LSTM.
    """
    batch_size, _, n_gaussians, z_dim = mu.shape
    pi_flat = pi[:, 0, :]  # (Batch, K)
    chosen_k = torch.multinomial(pi_flat, num_samples=1).squeeze(-1)  # (Batch,)

    batch_idx = torch.arange(batch_size, device=mu.device)
    chosen_mu = mu[batch_idx, 0, chosen_k, :]  # (Batch, z_dim)
    chosen_sigma = sigma[batch_idx, 0, chosen_k, :]  # (Batch, z_dim)

    z_next = chosen_mu + chosen_sigma * torch.randn_like(chosen_mu)
    return torch.clamp(z_next, min=-3.5, max=3.5).unsqueeze(1)


def _sample_sequence_batch(
    pi: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
) -> torch.Tensor:
    """
    Vectorized sequence sampling of z_{t+1} across all time steps in parallel:
    (Batch, SeqLen, K, z_dim) -> (Batch, SeqLen, z_dim).
    Eliminates slow Python time-step loops during Scheduled Sampling.
    """
    batch_size, seq_len, n_gaussians, z_dim = mu.shape
    pi_flat = pi.reshape(-1, n_gaussians)  # (Batch * SeqLen, K)
    chosen_k = torch.multinomial(pi_flat, num_samples=1).squeeze(-1)  # (Batch * SeqLen,)

    flat_idx = torch.arange(batch_size * seq_len, device=mu.device)
    mu_flat = mu.reshape(-1, n_gaussians, z_dim)
    sigma_flat = sigma.reshape(-1, n_gaussians, z_dim)

    chosen_mu = mu_flat[flat_idx, chosen_k, :]
    chosen_sigma = sigma_flat[flat_idx, chosen_k, :]

    z_next = chosen_mu + chosen_sigma * torch.randn_like(chosen_mu)
    return torch.clamp(z_next, min=-3.5, max=3.5).view(batch_size, seq_len, z_dim)


def _default_mdn_history() -> dict[str, list[Any]]:
    """Returns a fresh, complete history dictionary with all tracked metric keys."""
    return {
        "train_loss": [],
        "val_loss": [],
        "max_pi": [],
        "sigma": [],
        "grad_norm": [],
        "weight_norm": [],
        "step1_mse": [],
        "horizon_mse": [],
        "dream_rollouts": [],
    }


def save_mdnrnn_checkpoint(
    model: MDNRNN,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    history: dict[str, list[Any]],
    filepath: str = "/content/mdnrnn_checkpoint.pth",
) -> None:
    """Saves MDN-RNN weights, optimizer state, architecture hyperparameters, and loss history."""
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "z_dim": model.z_dim,
        "action_dim": model.action_dim,
        "hidden_dim": model.hidden_dim,
        "n_gaussians": model.n_gaussians,
        "history": history,
    }
    torch.save(checkpoint, filepath)


def load_mdnrnn_checkpoint(
    model: MDNRNN,
    filepath: str = "/content/mdnrnn_checkpoint.pth",
    optimizer: torch.optim.Optimizer | None = None,
    freeze: bool = False,
    device: torch.device = torch.device("cpu"),
) -> tuple[int, dict[str, list[Any]]]:
    """Restores an MDN-RNN checkpoint."""
    if not os.path.exists(filepath):
        print(f"⚠️ No checkpoint found at {filepath}. Starting fresh from epoch 0.")
        return 0, _default_mdn_history()

    checkpoint = torch.load(filepath, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    epoch = checkpoint.get("epoch", 0)
    history = checkpoint.get("history", _default_mdn_history())
    for key, default_val in _default_mdn_history().items():
        history.setdefault(key, default_val)

    if freeze:
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        print(f"🧊 MDN-RNN (Epoch {epoch}) loaded and FROZEN for inference.")
    else:
        model.train()
        for param in model.parameters():
            param.requires_grad = True
        print(f"🔥 MDN-RNN (Epoch {epoch}) loaded. Ready to RESUME training.")

    return epoch, history


def train_mdnrnn_epoch(
    model: MDNRNN,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    writer: SummaryWriter | None = None,
    current_epoch: int | None = None,
    noise_std: float = 0.02,
    ss_prob: float = 0.0,
) -> tuple[float, float, float]:
    """
    Executes one fast, cuDNN-accelerated training epoch with:
    - Latent Gaussian noise injection (`noise_std`).
    - Vectorized 2-pass Scheduled Sampling (`ss_prob`) without Python step loops.
    """
    model.train()
    loss_sum = 0.0
    max_pi_sum = 0.0
    sigma_sum = 0.0
    num_batches = len(dataloader)

    for batch_idx, (inputs, targets) in enumerate(dataloader):
        inputs = inputs.to(device)
        targets = targets.to(device)

        z_gt = inputs[:, :, : model.z_dim]
        a_in = inputs[:, :, model.z_dim :]

        z_noisy = z_gt + torch.randn_like(z_gt) * noise_std if noise_std > 0.0 else z_gt

        optimizer.zero_grad()

        if ss_prob <= 0.0:
            pi, mu, sigma, _ = model(z_noisy, a_in)
        else:
            # Pass 1: Parallel rollout to generate predicted next states z_hat_{1..T}
            with torch.no_grad():
                pi_1, mu_1, sigma_1, _ = model(z_noisy, a_in)
                pred_zs = _sample_sequence_batch(pi_1, mu_1, sigma_1)

                # Shift predictions by 1 step so pred_zs[:, t-1] replaces z_noisy[:, t]
                mask = (
                    torch.rand((z_noisy.size(0), z_noisy.size(1) - 1, 1), device=device) < ss_prob
                )
                z_later = torch.where(mask, pred_zs[:, :-1, :], z_noisy[:, 1:, :])
                z_mixed = torch.cat([z_noisy[:, :1, :], z_later], dim=1)

            # Pass 2: Parallel cuDNN forward pass on mixed ground-truth / predicted sequence
            pi, mu, sigma, _ = model(z_mixed, a_in)

        loss = mdn_loss_function(pi, mu, sigma, targets)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        loss_val = float(loss.item())
        loss_sum += loss_val

        if writer is not None and current_epoch is not None:
            global_step = (current_epoch - 1) * num_batches + batch_idx
            writer.add_scalar("Batch/Train_NLL", loss_val, global_step)

        with torch.no_grad():
            max_pi_vals, _ = torch.max(pi, dim=-1)
            max_pi_sum += float(max_pi_vals.mean().item())
            sigma_sum += float(sigma.mean().item())

    return loss_sum / num_batches, max_pi_sum / num_batches, sigma_sum / num_batches


def validate_mdnrnn_epoch(
    model: MDNRNN,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    """Evaluates the MDN-RNN on held-out validation sequences without gradient updates."""
    model.eval()
    val_loss_sum = 0.0

    with torch.no_grad():
        for batch_inputs, batch_targets in dataloader:
            batch_inputs = batch_inputs.to(device)
            batch_targets = batch_targets.to(device)

            z_input = batch_inputs[:, :, : model.z_dim]
            action_input = batch_inputs[:, :, model.z_dim :]

            pi, mu, sigma, _ = model(z_input, action_input)
            loss = mdn_loss_function(pi, mu, sigma, batch_targets)
            val_loss_sum += float(loss.item())

    return val_loss_sum / len(dataloader)


def extract_mdn_react_metrics(
    model: MDNRNN,
    vae: nn.Module,
    fixed_z_seed: torch.Tensor,
    fixed_actions: torch.Tensor,
    fixed_real_zs: torch.Tensor,
) -> tuple[np.ndarray, float, float, float]:
    """Evaluates a fixed validation sequence at the end of an epoch."""
    model.eval()
    vae.eval()
    with torch.no_grad():
        dreamed_zs = dream_rollout(model, fixed_z_seed, fixed_actions, temperature=0.0)

        step1_mse = float(F.mse_loss(dreamed_zs[0], fixed_real_zs[0]).item())
        horizon_mse = float(F.mse_loss(dreamed_zs, fixed_real_zs).item())

        dream_imgs = vae.decode(dreamed_zs)  # type: ignore[operator]
        imgs_np = dream_imgs.cpu().permute(0, 2, 3, 1).numpy()
        imgs_uint8 = (imgs_np * 255.0).astype(np.uint8)

        weight_norm = float(torch.norm(model.fc_mu.weight.data).item())

    return imgs_uint8, step1_mse, horizon_mse, weight_norm


def export_mdn_react_history(
    history: dict[str, list[Any]],
    vae: nn.Module,
    fixed_real_zs: torch.Tensor,
    filepath: str,
) -> None:
    """Saves MDN-RNN training evolution as a compressed .npz archive for React."""
    vae.eval()
    with torch.no_grad():
        real_imgs = vae.decode(fixed_real_zs).cpu().permute(0, 2, 3, 1).numpy()  # type: ignore[operator]
        real_uint8 = (real_imgs * 255.0).astype(np.uint8)

    np.savez_compressed(
        filepath,
        dream_rollouts=np.array(history["dream_rollouts"]),
        real_rollout=real_uint8,
        train_loss=np.array(history["train_loss"]),
        val_loss=np.array(history["val_loss"]),
        step1_mse=np.array(history["step1_mse"]),
        horizon_mse=np.array(history["horizon_mse"]),
        max_pi=np.array(history["max_pi"]),
        sigma=np.array(history["sigma"]),
        grad_norms=np.array(history["grad_norm"]),
        weight_norms=np.array(history["weight_norm"]),
    )
    print(f"React evolution archive saved: {os.path.basename(filepath)}")


def train_memory_model(
    model: MDNRNN,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    writer: SummaryWriter,
    history: dict[str, list[Any]],
    epochs_to_run: int = 100,
    save_dir: str = "/content",
    vae: nn.Module | None = None,
    val_dataset: Dataset | None = None,
    evolution_horizon: int = 8,
    noise_std: float = 0.02,
    max_ss_prob: float = 0.25,
    ss_warmup_epochs: int = 30,
) -> dict[str, list[Any]]:
    """
    Executes the full MDN-RNN training loop with Scheduled Sampling curriculum,
    Latent Noise Injection, checkpointing, and optional React evolution export.
    """
    os.makedirs(save_dir, exist_ok=True)
    for key, default_val in _default_mdn_history().items():
        history.setdefault(key, default_val)

    start_epoch = len(history["train_loss"])

    track_evolution = vae is not None and val_dataset is not None
    if track_evolution:
        sample_in, sample_target = val_dataset[0]  # type: ignore[index]
        h_steps = min(evolution_horizon, sample_in.size(0) - 1)
        fixed_z_seed = sample_in[0, : model.z_dim].unsqueeze(0).to(device)
        fixed_actions = sample_in[:h_steps, model.z_dim :].unsqueeze(0).to(device)
        fixed_real_zs = sample_target[:h_steps].to(device)

    best_val_loss = float("inf")
    if len(history["val_loss"]) > 0:
        best_val_loss = min(history["val_loss"])

    current_epoch = start_epoch

    try:
        for epoch_offset in range(epochs_to_run):
            current_epoch = start_epoch + epoch_offset + 1

            # Ramps smoothly from 0.0 -> max_ss_prob over `ss_warmup_epochs`,
            # then stays constant across any subsequent training calls
            progress = current_epoch / max(1, ss_warmup_epochs)
            current_ss_prob = min(max_ss_prob, progress * max_ss_prob)

            train_loss, max_pi, mean_sigma = train_mdnrnn_epoch(
                model=model,
                dataloader=train_loader,
                optimizer=optimizer,
                device=device,
                writer=writer,
                current_epoch=current_epoch,
                noise_std=noise_std,
                ss_prob=current_ss_prob,
            )
            val_loss = validate_mdnrnn_epoch(model, val_loader, device)

            grad_norm = 0.0
            if model.rnn.weight_hh_l0.grad is not None:
                grad_norm = float(torch.norm(model.rnn.weight_hh_l0.grad).item())

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["max_pi"].append(max_pi)
            history["sigma"].append(mean_sigma)
            history["grad_norm"].append(grad_norm)

            writer.add_scalar("Loss/Train_NLL_Epoch", train_loss, current_epoch)
            writer.add_scalar("Loss/Val_NLL_Epoch", val_loss, current_epoch)
            writer.add_scalar("Diagnostics/Max_Pi", max_pi, current_epoch)
            writer.add_scalar("Diagnostics/Mean_Sigma", mean_sigma, current_epoch)
            writer.add_scalar("Diagnostics/Grad_Norm", grad_norm, current_epoch)
            writer.add_scalar("Diagnostics/Scheduled_Sampling_Prob", current_ss_prob, current_epoch)

            if track_evolution and vae is not None:
                imgs_uint8, step1_mse, horizon_mse, weight_norm = extract_mdn_react_metrics(
                    model=model,
                    vae=vae,
                    fixed_z_seed=fixed_z_seed,
                    fixed_actions=fixed_actions,
                    fixed_real_zs=fixed_real_zs,
                )
                history["dream_rollouts"].append(imgs_uint8)
                history["step1_mse"].append(step1_mse)
                history["horizon_mse"].append(horizon_mse)
                history["weight_norm"].append(weight_norm)

                writer.add_scalar("Diagnostics/Step1_Latent_MSE", step1_mse, current_epoch)
                writer.add_scalar("Diagnostics/Horizon_Latent_MSE", horizon_mse, current_epoch)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_mdnrnn_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=current_epoch,
                    history=history,
                    filepath=os.path.join(save_dir, "mdnrnn_best.pth"),
                )

            writer.flush()
            print(
                f"Epoch {current_epoch:03d} | Train NLL: {train_loss:.4f} | "
                f"Val NLL: {val_loss:.4f} | SS: {current_ss_prob:.2f} | "
                f"Max π: {max_pi:.3f} | σ: {mean_sigma:.3f}"
            )

    except KeyboardInterrupt:
        print(f"\nTraining manually paused at epoch {current_epoch}. Saving current state...")

    save_mdnrnn_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=current_epoch,
        history=history,
        filepath=os.path.join(save_dir, "mdnrnn_checkpoint.pth"),
    )

    if track_evolution and vae is not None and len(history["dream_rollouts"]) > 0:
        export_mdn_react_history(
            history=history,
            vae=vae,
            fixed_real_zs=fixed_real_zs,
            filepath=os.path.join(save_dir, "react_mdn_evolution.npz"),
        )

    return history


def sample_from_mdn(
    pi: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Samples a single next latent state z_{t+1} from the final time step of the MDN output."""
    pi_last = pi[0, -1, :]
    mu_last = mu[0, -1, :, :]
    sigma_last = sigma[0, -1, :, :]

    if temperature > 0.0:
        pi_probs = torch.softmax(torch.log(pi_last + 1e-8) / temperature, dim=0)
        chosen_idx = int(D.Categorical(probs=pi_probs).sample().item())
        chosen_mu = mu_last[chosen_idx]
        chosen_sigma = sigma_last[chosen_idx] * (temperature**0.5)
        z_sampled = D.Normal(chosen_mu, chosen_sigma).sample()
    else:
        chosen_idx = int(torch.argmax(pi_last).item())
        z_sampled = mu_last[chosen_idx]

    return z_sampled.unsqueeze(0)


def dream_rollout(
    rnn: MDNRNN,
    z_seed: torch.Tensor,
    actions: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Runs the MDN-RNN autoregressively in closed-loop "dream mode"."""
    rnn.eval()
    horizon = actions.size(1)
    hidden: tuple[torch.Tensor, torch.Tensor] | None = None
    current_z = z_seed.unsqueeze(1)
    dreamed_zs: list[torch.Tensor] = []

    with torch.no_grad():
        for t in range(horizon):
            current_action = actions[:, t : t + 1, :]
            pi, mu, sigma, hidden = rnn(current_z, current_action, hidden)
            next_z = sample_from_mdn(pi, mu, sigma, temperature=temperature)
            dreamed_zs.append(next_z.squeeze(0))
            current_z = next_z.unsqueeze(1)

    return torch.stack(dreamed_zs, dim=0)


def plot_dream_comparison(
    vae: nn.Module,
    rnn: MDNRNN,
    dataset: Dataset,
    device: torch.device,
    idx: int = 42,
    temperature: float = 1.0,
) -> Figure:
    """Compares a single ground-truth next frame against the MDN-RNN's 1-step prediction."""
    vae.eval()
    rnn.eval()

    batch_inputs, batch_targets = dataset[idx]
    batch_inputs = batch_inputs.unsqueeze(0).to(device)
    z_input = batch_inputs[:, :, : rnn.z_dim]
    action_input = batch_inputs[:, :, rnn.z_dim :]
    real_next_z = batch_targets[-1].unsqueeze(0).to(device)

    with torch.no_grad():
        pi, mu, sigma, _ = rnn(z_input, action_input)
        predicted_z = sample_from_mdn(pi, mu, sigma, temperature)
        real_img_tensor = vae.decode(real_next_z)  # type: ignore[operator]
        pred_img_tensor = vae.decode(predicted_z)  # type: ignore[operator]

    real_img = real_img_tensor.squeeze(0).cpu().permute(1, 2, 0).numpy()
    pred_img = pred_img_tensor.squeeze(0).cpu().permute(1, 2, 0).numpy()

    fig = Figure(figsize=(8, 4))
    axes = fig.subplots(1, 2)

    axes[0].imshow(real_img)
    axes[0].set_title("Ground Truth (Real World)")
    axes[0].axis("off")

    axes[1].imshow(pred_img)
    axes[1].set_title(f"Predicted Next Frame (Temp: {temperature})")
    axes[1].axis("off")

    fig.tight_layout()
    return fig


def plot_dream_rollout(
    vae: nn.Module,
    rnn: MDNRNN,
    dataset: Dataset,
    device: torch.device,
    idx: int = 42,
    horizon: int = 8,
    temperature: float = 0.5,
) -> Figure:
    """Visualizes a multi-step autoregressive rollout."""
    vae.eval()
    rnn.eval()

    batch_inputs, batch_targets = dataset[idx]
    seq_len = batch_inputs.size(0)
    horizon = min(horizon, seq_len - 1)

    z_seed = batch_inputs[0, : rnn.z_dim].unsqueeze(0).to(device)
    actions = batch_inputs[:horizon, rnn.z_dim :].unsqueeze(0).to(device)
    real_zs = batch_targets[:horizon].to(device)

    dreamed_zs = dream_rollout(rnn, z_seed, actions, temperature=temperature)

    with torch.no_grad():
        real_imgs = vae.decode(real_zs).cpu().permute(0, 2, 3, 1).numpy()  # type: ignore[operator]
        dream_imgs = vae.decode(dreamed_zs).cpu().permute(0, 2, 3, 1).numpy()  # type: ignore[operator]

    fig = Figure(figsize=(2.2 * horizon, 4.8))
    axes = fig.subplots(2, horizon)
    fig.suptitle(f"Closed-Loop Dream Rollout ({horizon} Steps, Temp={temperature})", fontsize=13)

    for t in range(horizon):
        axes[0, t].imshow(real_imgs[t])
        axes[0, t].set_title(f"Real t+{t + 1}", fontsize=9)
        axes[0, t].axis("off")

        axes[1, t].imshow(dream_imgs[t])
        axes[1, t].set_title(f"Dream t+{t + 1}", fontsize=9)
        axes[1, t].axis("off")

    fig.tight_layout()
    return fig


class _MDNRNNStepInference(nn.Module):
    """ONNX export wrapper for single-step browser inference (SeqLen = 1)."""

    def __init__(self, model: MDNRNN) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        z: torch.Tensor,
        action: torch.Tensor,
        h_in: torch.Tensor,
        c_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pi, mu, sigma, (h_out, c_out) = self.model(
            z.unsqueeze(1),
            action.unsqueeze(1),
            (h_in, c_in),
        )
        return pi.squeeze(1), mu.squeeze(1), sigma.squeeze(1), h_out, c_out


def export_mdnrnn_assets(
    model: MDNRNN,
    device: torch.device,
    out_dir: str = "/content/export",
    history: dict[str, list[Any]] | None = None,
) -> None:
    """Exports the MDN-RNN as a self-contained single-file ONNX graph plus JSON metadata."""
    os.makedirs(out_dir, exist_ok=True)
    onnx_path = os.path.join(out_dir, "mdnrnn.onnx")
    meta_path = os.path.join(out_dir, "mdnrnn_meta.json")

    wrapper = _MDNRNNStepInference(model).to(device).eval()

    dummy_z = torch.randn(1, model.z_dim, device=device)
    dummy_action = torch.randn(1, model.action_dim, device=device)
    dummy_h = torch.zeros(1, 1, model.hidden_dim, device=device)
    dummy_c = torch.zeros(1, 1, model.hidden_dim, device=device)

    print("Exporting MDN-RNN to ONNX...")
    torch.onnx.export(
        wrapper,
        (dummy_z, dummy_action, dummy_h, dummy_c),
        onnx_path,
        export_params=True,
        opset_version=18,
        input_names=["z", "action", "h_in", "c_in"],
        output_names=["pi", "mu", "sigma", "h_out", "c_out"],
    )

    data_path = f"{onnx_path}.data"
    if os.path.exists(data_path):
        print(f"Merging external weights into {os.path.basename(onnx_path)}...")
        merged = onnx.load(onnx_path, load_external_data=True)
        onnx.save_model(merged, onnx_path, save_as_external_data=False)
        os.remove(data_path)

    meta: dict[str, Any] = {
        "z_dim": model.z_dim,
        "action_dim": model.action_dim,
        "hidden_dim": model.hidden_dim,
        "n_gaussians": model.n_gaussians,
    }
    if history is not None:
        meta["history"] = {
            k: [float(x) for x in v] for k, v in history.items() if k != "dream_rollouts"
        }

    with open(meta_path, "w") as f:
        json.dump(meta, f)

    print("✅ Export complete! mdnrnn.onnx and mdnrnn_meta.json are ready for React.")


def plot_mdn_diagnostics(
    model: MDNRNN,
    dataset: Dataset,
    device: torch.device,
    history: dict[str, list[Any]],
    max_horizon: int = 25,
    num_eval_sequences: int = 32,
) -> Figure:
    """
    Creates a 3-panel diagnostic figure for the Memory Model:
    1. Train vs. Validation NLL Loss
    2. Multi-step Open-Loop Latent Drift (MSE over forecast horizon k=1..max_horizon)
    3. Gaussian Mixture Weights (pi_1..pi_5) across a single episode (Mode Specialization)
    """
    model.eval()
    fig = Figure(figsize=(16, 4.8))
    axes = fig.subplots(1, 3)

    # --- Plot 1: NLL Loss Curve ---
    axes[0].plot(history["train_loss"], label="Train NLL", color="#1d4ed8", linewidth=2)
    if len(history.get("val_loss", [])) > 0:
        axes[0].plot(history["val_loss"], label="Val NLL", color="#0d9488", linewidth=2)
    axes[0].set_title("1. Negative Log-Likelihood (NLL)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("NLL Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # --- Plot 2: Open-Loop Horizon Drift ---
    sample_indices = np.linspace(
        0, len(dataset) - 1, min(num_eval_sequences, len(dataset)), dtype=int
    )
    horizon_errors = np.zeros(max_horizon)
    valid_count = 0

    with torch.no_grad():
        for idx in sample_indices:
            inputs, targets = dataset[int(idx)]
            if inputs.size(0) <= max_horizon:
                continue
            z_seed = inputs[0, : model.z_dim].unsqueeze(0).to(device)
            actions = inputs[:max_horizon, model.z_dim :].unsqueeze(0).to(device)
            real_zs = targets[:max_horizon].to(device)

            dream_det = dream_rollout(model, z_seed, actions, temperature=0.0)
            mse_per_step = torch.mean((dream_det - real_zs) ** 2, dim=-1).cpu().numpy()
            horizon_errors += mse_per_step
            valid_count += 1

    if valid_count > 0:
        horizon_errors /= valid_count

    steps = np.arange(1, max_horizon + 1)
    axes[1].plot(steps, horizon_errors, marker="o", markersize=4, color="#7c3aed", linewidth=2)
    axes[1].set_title("2. Closed-Loop Latent Drift")
    axes[1].set_xlabel("Dream Horizon Step k")
    axes[1].set_ylabel("Latent MSE ||z_dream - z_real||²")
    axes[1].grid(True, alpha=0.3)

    # --- Plot 3: Gaussian Component Specialization (pi_1 .. pi_K) ---
    sample_in, _ = dataset[0]
    with torch.no_grad():
        z_in = sample_in[:, : model.z_dim].unsqueeze(0).to(device)
        a_in = sample_in[:, model.z_dim :].unsqueeze(0).to(device)
        pi, _, _, _ = model(z_in, a_in)
        pi_np = pi.squeeze(0).cpu().numpy()  # (SeqLen, n_gaussians)

    for k in range(model.n_gaussians):
        axes[2].plot(pi_np[:, k], label=f"Mode π_{k + 1}", linewidth=1.6, alpha=0.85)
    axes[2].set_title("3. Mixture Responsibility over Time")
    axes[2].set_xlabel("Time Step t")
    axes[2].set_ylabel("Component Weight π_k")
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    return fig


class DreamExplorer:
    """Backend helper for interactive dream rollout inspection in notebooks (no ipywidgets)."""

    def __init__(
        self,
        vae: nn.Module,
        rnn: MDNRNN,
        dataset: Dataset,
        device: torch.device,
    ) -> None:
        self.vae = vae.eval()
        self.rnn = rnn.eval()
        self.dataset = dataset
        self.device = device

    @staticmethod
    def _extract_car_center(frame_uint8: np.ndarray, scale: float) -> tuple[float, float] | None:
        """Finds the centroid (x, y) of the red car pixels in a 64x64 frame."""
        red_mask = (
            (frame_uint8[:, :, 0] > 180) & (frame_uint8[:, :, 1] < 80) & (frame_uint8[:, :, 2] < 80)
        )
        ys, xs = np.where(red_mask)
        if len(xs) == 0:
            return None
        return float(xs.mean() + 0.5) * scale, float(ys.mean() + 0.5) * scale

    @staticmethod
    def _draw_trajectory(
        pil_img: Image.Image,
        points: list[tuple[float, float] | None],
        color_rgb: tuple[int, int, int],
    ) -> Image.Image:
        """Draws a fading trajectory line with start marker and intermediate waypoints."""
        valid_pts = [p for p in points if p is not None]
        if len(valid_pts) < 2:
            return pil_img

        overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        r, g, b = color_rgb

        # Draw fading path segments from t=0 to t=horizon_step
        for i in range(1, len(valid_pts)):
            alpha = int(60 + 195 * (i / (len(valid_pts) - 1)))
            draw.line([valid_pts[i - 1], valid_pts[i]], fill=(r, g, b, alpha), width=3)
            px, py = valid_pts[i]
            draw.ellipse([px - 2.5, py - 2.5, px + 2.5, py + 2.5], fill=(r, g, b, alpha))

        # Mark initial position (t=0) with a hollow ring
        sx, sy = valid_pts[0]
        draw.ellipse(
            [sx - 5, sy - 5, sx + 5, sy + 5],
            outline=(r, g, b, 220),
            fill=(255, 255, 255, 180),
            width=2,
        )

        combined = Image.alpha_composite(pil_img.convert("RGBA"), overlay)
        return combined.convert("RGB")

    def render_step(
        self,
        seq_idx: int,
        horizon_step: int,
        temperature: float = 0.2,
        img_size: int = 256,
        show_trajectory: bool = True,
    ) -> tuple[Image.Image, Image.Image]:
        """
        Returns (ground_truth_pil, dreamed_pil) at step `horizon_step` for sequence `seq_idx`,
        optionally overlaid with the car's trajectory from t=0 to t=horizon_step.
        """
        inputs, targets = self.dataset[seq_idx]
        max_h = inputs.size(0) - 1
        step = max(1, min(horizon_step, max_h))

        z_seed = inputs[0, : self.rnn.z_dim].unsqueeze(0).to(self.device)
        actions = inputs[:step, self.rnn.z_dim :].unsqueeze(0).to(self.device)

        # Full latent sequences from t=0 to t=step (length: step + 1)
        real_seq_zs = torch.cat([z_seed, targets[:step].to(self.device)], dim=0)
        dreamed_zs = dream_rollout(self.rnn, z_seed, actions, temperature=temperature)
        dream_seq_zs = torch.cat([z_seed, dreamed_zs], dim=0)

        with torch.no_grad():
            real_frames = self.vae.decode(real_seq_zs).cpu().permute(0, 2, 3, 1).numpy()  # type: ignore[operator]
            dream_frames = self.vae.decode(dream_seq_zs).cpu().permute(0, 2, 3, 1).numpy()  # type: ignore[operator]

        real_uint8 = (np.clip(real_frames, 0.0, 1.0) * 255.0).astype(np.uint8)
        dream_uint8 = (np.clip(dream_frames, 0.0, 1.0) * 255.0).astype(np.uint8)

        real_pil = Image.fromarray(real_uint8[-1]).resize((img_size, img_size), Image.NEAREST)
        dream_pil = Image.fromarray(dream_uint8[-1]).resize((img_size, img_size), Image.NEAREST)

        if show_trajectory:
            scale = img_size / 64.0
            real_pts = [self._extract_car_center(f, scale) for f in real_uint8]
            dream_pts = [self._extract_car_center(f, scale) for f in dream_uint8]

            real_pil = self._draw_trajectory(real_pil, real_pts, color_rgb=(37, 99, 235))
            dream_pil = self._draw_trajectory(dream_pil, dream_pts, color_rgb=(124, 58, 237))

        return real_pil, dream_pil
