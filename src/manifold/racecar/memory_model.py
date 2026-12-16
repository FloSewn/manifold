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
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm


class MDNRNN(nn.Module):
    """
    Mixture Density Network + LSTM (Memory Model) for latent state transitions.

    Instead of predicting a single deterministic next state z_{t+1}, the network
    outputs the parameters (pi, mu, sigma) of K diagonal Gaussian distributions.
    This captures stochasticity and multimodal futures (e.g. steering left vs. right).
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
        # Processes concatenated (latent state z_t + control action a_t) at each time step
        self.rnn = nn.LSTM(
            input_size=z_dim + action_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        # 2. Mixture Density Network (MDN) Projection Heads
        # pi: Mixing coefficients (probability of choosing each of the K Gaussians)
        self.fc_pi = nn.Linear(hidden_dim, n_gaussians)

        # mu: Predicted mean of z_{t+1} for each Gaussian component and each latent dim
        self.fc_mu = nn.Linear(hidden_dim, n_gaussians * z_dim)

        # sigma: Predicted standard deviation (uncertainty) for each component and dim
        self.fc_sigma = nn.Linear(hidden_dim, n_gaussians * z_dim)

    def forward(
        self,
        z: torch.Tensor,
        action: torch.Tensor,
        hidden: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # z shape:      (Batch, SeqLen, z_dim)
        # action shape: (Batch, SeqLen, action_dim)

        # 1. Concatenate latent state and action along the feature dimension
        rnn_input = torch.cat([z, action], dim=-1)

        # 2. Propagate sequence through the LSTM
        # out shape: (Batch, SeqLen, hidden_dim)
        out, next_hidden = self.rnn(rnn_input, hidden)

        # 3. Project hidden states to raw MDN parameters
        raw_pi = self.fc_pi(out)
        raw_mu = self.fc_mu(out)
        raw_sigma = self.fc_sigma(out)

        # 4. Reshape mu and sigma to separate Gaussian components from latent dimensions
        # Shape: (Batch, SeqLen, n_gaussians, z_dim)
        mu = raw_mu.view(-1, out.size(1), self.n_gaussians, self.z_dim)
        sigma = raw_sigma.view(-1, out.size(1), self.n_gaussians, self.z_dim)

        # 5. Apply mathematical constraints via activation functions:
        # - Mixing weights pi must form a valid categorical distribution (sum to 1)
        pi = F.softmax(raw_pi, dim=-1)
        # - Standard deviations sigma must be strictly positive (> 0)
        sigma = torch.exp(sigma)

        return pi, mu, sigma, next_hidden


class RNNDataset(Dataset):
    """
    Constructs time-shifted sequences (z_t, a_t) -> z_{t+1} from pre-encoded .npz rollouts.

    Long episodes are sliced into fixed-length windows (`seq_len`) for Truncated
    Backpropagation Through Time (BPTT).
    """

    def __init__(self, latent_dir: str, seq_len: int = 64) -> None:
        self.files = sorted(Path(latent_dir).glob("*.npz"))
        self.seq_len = seq_len
        self.inputs: list[np.ndarray] = []
        self.targets: list[np.ndarray] = []

        print(f"Loading {len(self.files)} latent episodes into memory...")
        for f in tqdm(self.files):
            with np.load(f) as data:
                z: np.ndarray = data["z"]  # Shape: (Frames, z_dim)
                actions: np.ndarray = data["actions"]  # Shape: (Frames, action_dim)

            # Slide a window of length `seq_len` across the episode
            for i in range(0, len(z) - seq_len):
                # Input sequence: states and actions from step t to t + seq_len - 1
                z_input = z[i : i + seq_len]
                a_input = actions[i : i + seq_len]

                # Target sequence: next states shifted by +1 time step (t + 1 to t + seq_len)
                z_target = z[i + 1 : i + seq_len + 1]

                # Combine state and action into a single feature vector: 
                # (seq_len, z_dim + action_dim)
                combined_input = np.concatenate([z_input, a_input], axis=-1)
                self.inputs.append(combined_input)
                self.targets.append(z_target)

        print(f"RNNDataset ready: {len(self.inputs)} sequences (SeqLen={seq_len}).")

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.inputs[idx], dtype=torch.float32),
            torch.tensor(self.targets[idx], dtype=torch.float32),
        )


def mdn_loss_function(
    pi: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    target_z: torch.Tensor,
) -> torch.Tensor:
    """
    Computes the Negative Log-Likelihood (NLL) under a K-component diagonal Gaussian Mixture Model.

    Formula: L = -log( sum_{k=1}^K pi_k * N(z_{t+1} | mu_k, sigma_k) )
    Evaluated in log-space using the Log-Sum-Exp trick to prevent numerical underflow.
    """
    # 1. Broadcast target_z across the K Gaussian components
    # Shape: (Batch, SeqLen, z_dim) -> (Batch, SeqLen, 1, z_dim)
    target_z_expanded = target_z.unsqueeze(2)

    # 2. Construct independent Normal distributions for every component k and latent dim d
    normal_dist = D.Normal(mu, sigma)

    # 3. Compute log-probability log N(z_d | mu_{k,d}, sigma_{k,d})
    # Shape: (Batch, SeqLen, n_gaussians, z_dim)
    log_prob = normal_dist.log_prob(target_z_expanded)

    # 4. Because latent dimensions are modeled with diagonal covariance (independent given k),
    # the joint log-density of component k is the sum over all z_dim dimensions
    # Shape: (Batch, SeqLen, n_gaussians)
    log_prob = torch.sum(log_prob, dim=3)

    # 5. Multiply by mixing weights pi_k in log-space: log(pi_k * N_k) = log(pi_k) + log(N_k)
    # Add small epsilon (1e-8) to avoid log(0) -> NaN
    log_pi = torch.log(pi + 1e-8)
    weighted_log_prob = log_pi + log_prob

    # 6. Marginalize over all K components using the numerically stable Log-Sum-Exp trick
    # Shape: (Batch, SeqLen)
    log_sum = torch.logsumexp(weighted_log_prob, dim=2)

    # 7. Minimize the negative log-likelihood averaged over batch and sequence length
    return -torch.mean(log_sum)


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
    """
    Restores an MDN-RNN checkpoint.
    - `freeze=True`: Sets eval mode and disables gradients (for Controller training / inference).
    - `freeze=False`: Restores optimizer state to seamlessly resume training.
    """
    empty_history: dict[str, list[Any]] = {
        "train_loss": [],
        "val_loss": [],
        "max_pi": [],
        "sigma": [],
    }
    if not os.path.exists(filepath):
        print(f"⚠️ No checkpoint found at {filepath}. Starting fresh from epoch 0.")
        return 0, empty_history

    # weights_only=False is required because the checkpoint dictionary stores history lists
    checkpoint = torch.load(filepath, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    epoch = checkpoint.get("epoch", 0)
    history = checkpoint.get("history", empty_history)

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
    current_epoch: int,
) -> tuple[float, float, float]:
    """Executes one full training epoch and returns average NLL loss, 
    max component confidence, and mean sigma."""
    model.train()
    loss_sum = 0.0
    max_pi_sum = 0.0
    sigma_sum = 0.0

    pbar = tqdm(dataloader, desc=f"Epoch {current_epoch} [MDN-Train]")
    for batch_inputs, batch_targets in pbar:
        batch_inputs = batch_inputs.to(device)
        batch_targets = batch_targets.to(device)

        # Split combined input tensor back into latent vectors z_t and actions a_t
        z_input = batch_inputs[:, :, : model.z_dim]
        action_input = batch_inputs[:, :, model.z_dim :]

        optimizer.zero_grad()

        # Forward pass (initial LSTM hidden state defaults to zeros when None)
        pi, mu, sigma, _ = model(z_input, action_input)
        loss = mdn_loss_function(pi, mu, sigma, batch_targets)

        # Backpropagation + gradient clipping (prevents exploding gradients in recurrent networks)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # Track diagnostic metrics without affecting the computation graph
        with torch.no_grad():
            # Highest component probability per step (measures mode collapse vs. 
            # confident specialization)
            max_pi_vals, _ = torch.max(pi, dim=-1)
            max_pi_sum += float(max_pi_vals.mean().item())
            # Average predicted standard deviation (measures epistemic/aleatoric uncertainty)
            sigma_sum += float(sigma.mean().item())

        loss_sum += float(loss.item())
        pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

    num_batches = len(dataloader)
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


def train_memory_model(
    model: MDNRNN,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    device: torch.device,
    writer: SummaryWriter,
    history: dict[str, list[Any]],
    epochs_to_run: int = 100,
    save_dir: str = "/content",
) -> dict[str, list[Any]]:
    """
    Main training orchestrator for the MDN-RNN Memory Model.

    Handles TensorBoard logging, best-validation checkpointing, and graceful
    KeyboardInterrupt handling when stopping training manually in notebooks.
    """
    os.makedirs(save_dir, exist_ok=True)
    checkpoint_path = os.path.join(save_dir, "mdnrnn_checkpoint.pth")
    best_model_path = os.path.join(save_dir, "mdnrnn_best.pth")

    start_epoch = len(history["train_loss"])
    best_val_loss = min(history["val_loss"]) if len(history["val_loss"]) > 0 else float("inf")

    current_epoch = start_epoch
    try:
        for epoch_offset in range(epochs_to_run):
            current_epoch = start_epoch + epoch_offset + 1

            # 1. Run one training epoch
            train_loss, avg_max_pi, avg_sigma = train_mdnrnn_epoch(
                model, train_loader, optimizer, device, current_epoch
            )

            history["train_loss"].append(train_loss)
            history["max_pi"].append(avg_max_pi)
            history["sigma"].append(avg_sigma)

            # 2. Log scalars to TensorBoard
            writer.add_scalar("MDN/Loss_Train", train_loss, current_epoch)
            writer.add_scalar("MDN/Confidence_MaxPi", avg_max_pi, current_epoch)
            writer.add_scalar("MDN/Uncertainty_Sigma", avg_sigma, current_epoch)

            # 3. Optional validation pass & best-model tracking
            if val_loader is not None:
                val_loss = validate_mdnrnn_epoch(model, val_loader, device)
                history["val_loss"].append(val_loss)
                writer.add_scalar("MDN/Loss_Validation", val_loss, current_epoch)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_mdnrnn_checkpoint(
                        model, optimizer, current_epoch, history, best_model_path
                    )
                    print(f"🌟 Saved new best MDN-RNN at epoch {current_epoch}!")

            # 4. Persist latest checkpoint and flush TensorBoard logs to disk
            save_mdnrnn_checkpoint(model, optimizer, current_epoch, history, checkpoint_path)
            writer.flush()

    except KeyboardInterrupt:
        print(f"\n⏸️ MDN-RNN training manually paused at epoch {current_epoch}. Saving state...")

    save_mdnrnn_checkpoint(model, optimizer, current_epoch, history, checkpoint_path)
    return history


def sample_from_mdn(
    pi: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    Samples a single next latent state z_{t+1} from the final time step of the MDN output.

    Temperature (tau) controls stochasticity (following Ha & Schmidhuber, 2018):
    - tau -> 0.0: Deterministic mode selection (argmax over pi, zero sampling noise).
    - tau = 1.0: Unmodified learned probability distribution.
    - tau > 1.0: Flattens component weights and scales variance by sqrt(tau) for higher diversity.
    """
    # Extract parameters at the last sequence step: (Batch=0, SeqLen=-1)
    pi_last = pi[0, -1, :]  # (n_gaussians,)
    mu_last = mu[0, -1, :, :]  # (n_gaussians, z_dim)
    sigma_last = sigma[0, -1, :, :]  # (n_gaussians, z_dim)

    if temperature > 0.0:
        # 1. Scale log-probabilities by temperature before re-normalizing with softmax
        pi_probs = torch.softmax(torch.log(pi_last + 1e-8) / temperature, dim=0)

        # 2. Sample which Gaussian mode k to use
        chosen_idx = int(D.Categorical(probs=pi_probs).sample().item())

        # 3. Extract mean and temperature-scaled standard deviation of the chosen Gaussian
        chosen_mu = mu_last[chosen_idx]
        chosen_sigma = sigma_last[chosen_idx] * (temperature**0.5)

        # 4. Draw a latent sample z ~ N(mu_k, sqrt(tau) * sigma_k)
        z_sampled = D.Normal(chosen_mu, chosen_sigma).sample()
    else:
        # Purely deterministic: pick the most probable Gaussian component's mean
        chosen_idx = int(torch.argmax(pi_last).item())
        z_sampled = mu_last[chosen_idx]

    return z_sampled.unsqueeze(0)  # Shape: (1, z_dim)


def dream_rollout(
    rnn: MDNRNN,
    z_seed: torch.Tensor,
    actions: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    Runs the MDN-RNN autoregressively in closed-loop "dream mode" 
    (open-loop w.r.t. real environment).

    Starting from `z_seed`, each predicted state z_{t+1} is fed directly back as the input
    for step t+1 without consulting ground-truth observations.

    Args:
        z_seed: Initial latent state of shape (1, z_dim).
        actions: Planned action sequence of shape (1, horizon, action_dim).
        temperature: Sampling temperature tau.

    Returns:
        Predicted latent trajectory of shape (horizon, z_dim).
    """
    rnn.eval()
    horizon = actions.size(1)
    hidden: tuple[torch.Tensor, torch.Tensor] | None = None
    current_z = z_seed.unsqueeze(1)  # (1, 1, z_dim)
    dreamed_zs: list[torch.Tensor] = []

    with torch.no_grad():
        for t in range(horizon):
            current_action = actions[:, t : t + 1, :]  # (1, 1, action_dim)
            pi, mu, sigma, hidden = rnn(current_z, current_action, hidden)
            next_z = sample_from_mdn(pi, mu, sigma, temperature=temperature)  # (1, z_dim)
            dreamed_zs.append(next_z.squeeze(0))
            # Feed the hallucinated state back into the next recurrent step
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

    # 1. Fetch a sequence and add batch dimension: (1, SeqLen, z_dim + action_dim)
    batch_inputs, batch_targets = dataset[idx]
    batch_inputs = batch_inputs.unsqueeze(0).to(device)
    z_input = batch_inputs[:, :, : rnn.z_dim]
    action_input = batch_inputs[:, :, rnn.z_dim :]

    # Ground-truth latent vector for the step immediately following the sequence
    real_next_z = batch_targets[-1].unsqueeze(0).to(device)

    with torch.no_grad():
        # 2. Predict next-step Gaussian mixture parameters and sample z_{t+1}
        pi, mu, sigma, _ = rnn(z_input, action_input)
        predicted_z = sample_from_mdn(pi, mu, sigma, temperature)

        # 3. Decode both latent vectors back into 64x64 RGB pixel space via the frozen VAE
        real_img_tensor = vae.decode(real_next_z)  # type: ignore[operator]
        pred_img_tensor = vae.decode(predicted_z)  # type: ignore[operator]

    # Convert (1, C, H, W) tensors to (H, W, C) NumPy arrays for Matplotlib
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
    """Visualizes a multi-step autoregressive rollout 
    (top: Ground Truth, bottom: MDN-RNN Rollout)."""
    vae.eval()
    rnn.eval()

    batch_inputs, batch_targets = dataset[idx]
    seq_len = batch_inputs.size(0)
    horizon = min(horizon, seq_len - 1)

    # Seed the rollout with the initial latent state z_0 and the sequence of ground-truth actions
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
    """
    ONNX export wrapper for single-step browser inference (SeqLen = 1).

    Unpacks the LSTM hidden state tuple (h, c) into explicit flat tensor inputs and
    outputs so `onnxruntime-web` can pass recurrent state across frames cleanly.
    """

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
        # Expand (1, dim) -> (1, 1, dim) for batch_first=True LSTM, then squeeze SeqLen back out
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

    # Dummy tensors matching single-step browser inference shapes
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
        opset_version=14,
        input_names=["z", "action", "h_in", "c_in"],
        output_names=["pi", "mu", "sigma", "h_out", "c_out"],
    )

    # Merge any external `.onnx.data` weight shards into a single standalone `.onnx` file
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
        meta["history"] = history

    with open(meta_path, "w") as f:
        json.dump(meta, f)

    print("✅ Export complete! mdnrnn.onnx and mdnrnn_meta.json are ready for React.")
