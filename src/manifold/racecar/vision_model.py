import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.onnx
import torchvision
from matplotlib.figure import Figure
from PIL import Image
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm.notebook import tqdm


class AddCoords(nn.Module):
    """Fügt X- und Y-Koordinatenkanäle zu einem Tensor hinzu."""

    def __init__(self) -> None:
        super(AddCoords, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (Batch, Channels, Height, Width)
        batch_size, _, height, width = x.size()

        # 1. Erzeuge lineare Werte von -1.0 bis 1.0
        # Wichtig: Wir nutzen x.device, damit die Koordinaten automatisch auf
        # der gleichen GPU/CPU landen wie das Bild!
        xx_coords = torch.linspace(-1.0, 1.0, steps=width, device=x.device)
        yy_coords = torch.linspace(-1.0, 1.0, steps=height, device=x.device)

        # 2. Zu 2D-Grittern expandieren
        # xx_channel: (Height, Width)
        xx_channel, yy_channel = torch.meshgrid(xx_coords, yy_coords, indexing="xy")

        # 3. Batch- und Channel-Dimension hinzufügen: (1, 1, Height, Width)
        xx_channel = xx_channel.unsqueeze(0).unsqueeze(0)
        yy_channel = yy_channel.unsqueeze(0).unsqueeze(0)

        # 4. Für den gesamten Batch kopieren: (Batch, 1, Height, Width)
        xx_channel = xx_channel.repeat(batch_size, 1, 1, 1)
        yy_channel = yy_channel.repeat(batch_size, 1, 1, 1)

        # 5. An das Originalbild anheften: Aus 3 Channels werden 5 Channels
        output = torch.cat([x, xx_channel, yy_channel], dim=1)

        return output


class VisionModelVAE(nn.Module):
    def __init__(
        self,
        input_shape: tuple[int, int, int] = (3, 64, 64),
        latent_dim: int = 32,
        hidden_channels: list[int] | None = None,
    ) -> None:
        super(VisionModelVAE, self).__init__()

        # Wird bei jeder Instanziierung frisch und sicher angelegt
        if hidden_channels is None:
            hidden_channels = [32, 64, 128, 256]

        self.latent_dim = latent_dim
        self.input_shape = input_shape

        # ==========================================
        # 1. ENCODER MIT COORD-CONV
        # ==========================================
        self.add_coords = AddCoords()
        modules: list[nn.Module] = []
        in_channels: int = input_shape[0] + 2

        for h_dim in hidden_channels:
            modules.append(
                nn.Conv2d(in_channels, out_channels=h_dim, kernel_size=4, stride=2, padding=1)
            )
            modules.append(nn.ReLU())
            in_channels = h_dim

        self.encoder_convs = nn.Sequential(*modules)

        with torch.no_grad():
            dummy_input = torch.zeros(1, *input_shape)
            dummy_with_coords = self.add_coords(dummy_input)
            dummy_output = self.encoder_convs(dummy_with_coords)
            self.conv_out_shape = tuple(dummy_output.shape[1:])
            self.flatten_size = int(torch.prod(torch.tensor(self.conv_out_shape)))

        self.fc_mu = nn.Linear(self.flatten_size, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_size, latent_dim)

        # ==========================================
        # 2. DECODER
        # ==========================================
        self.fc_decode = nn.Linear(latent_dim, self.flatten_size)
        decoder_modules: list[nn.Module] = []

        # Wir erzeugen eine umgekehrte Kopie für den Decoder
        reversed_channels = hidden_channels[::-1]

        # WICHTIG: Hier iterieren wir jetzt über reversed_channels!
        for i in range(len(reversed_channels) - 1):
            decoder_modules.append(
                nn.ConvTranspose2d(
                    in_channels=reversed_channels[i],
                    out_channels=reversed_channels[i + 1],
                    kernel_size=4,
                    stride=2,
                    padding=1,
                )
            )
            decoder_modules.append(nn.ReLU())

        # Letzte Schicht (bringt die Kanäle zurück auf RGB)
        decoder_modules.append(
            nn.ConvTranspose2d(
                in_channels=reversed_channels[-1],
                out_channels=input_shape[0],
                kernel_size=4,
                stride=2,
                padding=1,
            )
        )
        decoder_modules.append(nn.Sigmoid())
        self.decoder = nn.Sequential(*decoder_modules)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_with_coords = self.add_coords(x)
        hidden = self.encoder_convs(x_with_coords)
        hidden = torch.flatten(hidden, start_dim=1)
        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        hidden = self.fc_decode(z)
        hidden = hidden.view(-1, *self.conv_out_shape)
        reconstruction = self.decoder(hidden)
        return reconstruction

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z)
        return reconstruction, mu, logvar


def vae_loss_function_bce(
    reconstruction: torch.Tensor,
    original: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # WICHTIG: Für BCE MÜSSEN die Werte strikt zwischen 0.0 und 1.0 liegen.
    # Da unser Decoder ein nn.Sigmoid() am Ende hat und der DataLoader
    # durch 255.0 teilt, ist diese Bedingung bei uns perfekt erfüllt!

    # 1. Base Loss mit BCE statt MSE (reduction='none' behält die Tensor-Form bei)
    base_bce: torch.Tensor = torch.nn.functional.binary_cross_entropy(
        reconstruction, original, reduction="none"
    )

    # 2. Unsere Maske für das kleine rote Auto
    # Kanal 0 ist Blau, Kanal 2 ist Rot (da OpenCV standardmäßig BGR nutzt)
    color_diff: torch.Tensor = torch.abs(original[:, 0, :, :] - original[:, 2, :, :])
    is_car: torch.Tensor = (color_diff > 0.1).float().unsqueeze(1)
    # Faktor 9 für das Auto, Faktor 1 für den Rest
    weight_mask: torch.Tensor = 1.0 + (is_car * 9.0)
    weighted_bce: torch.Tensor = base_bce * weight_mask

    # Durch Batch-Size teilen, damit die Metriken über Batches hinweg vergleichbar bleiben
    batch_size: float = float(original.size(0))

    # 3. Maske auf den BCE-Loss anwenden
    recon_loss: torch.Tensor = torch.sum(weighted_bce) / batch_size

    # 4. KL Divergence (bleibt absolut identisch)
    kl_divergence: torch.Tensor = (
        -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_size
    )

    # 5. Gesamter Loss
    total_loss: torch.Tensor = recon_loss + (beta * kl_divergence)

    return total_loss, recon_loss, kl_divergence


class RolloutDataset(Dataset):
    def __init__(self, data_dir: str) -> None:
        self.data_dir: str = data_dir

        # Alle .npz Dateien im Ordner finden und sortieren
        self.file_names: list[str] = [f for f in os.listdir(data_dir) if f.endswith(".npz")]
        self.file_names.sort()

        self.cumulative_lengths: list[int] = []
        self.total_frames: int = 0

        print("Analysiere Datensatz...")
        for f_name in self.file_names:
            path: str = os.path.join(self.data_dir, f_name)
            # Wir lesen nur den Header der Arrays, nicht die Daten selbst
            with np.load(path) as data:
                num_frames: int = data["obs"].shape[0]
                self.total_frames += num_frames
                self.cumulative_lengths.append(self.total_frames)

        print(
            f"Datensatz bereit: {len(self.file_names)} Dateien, {self.total_frames} Frames gesamt."
        )

        # Caching-System für die aktuell geöffnete Datei (spart extremes I/O)
        self.current_file_idx: int = -1
        self.current_obs_data: np.ndarray | None = None

    def __len__(self) -> int:
        return self.total_frames

    def __getitem__(self, idx: int) -> torch.Tensor:
        # 1. Herausfinden, in welcher Datei dieser Index liegt (via Binärsuche oder Schleife)
        file_idx: int = 0
        for i, cum_len in enumerate(self.cumulative_lengths):
            if idx < cum_len:
                file_idx = i
                break

        # 2. Datei nur von der Festplatte laden, wenn sie nicht schon im RAM ist
        if file_idx != self.current_file_idx:
            path: str = os.path.join(self.data_dir, self.file_names[file_idx])
            with np.load(path) as data:
                # Kopie in den RAM ziehen
                self.current_obs_data = data["obs"].copy()
            self.current_file_idx = file_idx

        # 3. Den lokalen Index innerhalb der aktuellen Datei berechnen
        local_idx: int = idx
        if file_idx > 0:
            local_idx = idx - self.cumulative_lengths[file_idx - 1]

        assert self.current_obs_data is not None

        # 4. Frame extrahieren (Shape: 64, 64, 3, dtype: uint8, Werte: 0-255)
        frame: np.ndarray = self.current_obs_data[local_idx]

        # 5. Konvertierung für PyTorch:
        # Neuronale Netze hassen Ganzzahlen (0-255). Sie wollen Floats (0.0 bis 1.0).
        # Außerdem erwartet PyTorch das Format (Channels, Height, Width), nicht (H, W, C).
        tensor: torch.Tensor = torch.from_numpy(frame).float()
        tensor = tensor.permute(2, 0, 1) / 255.0

        return tensor


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    history: dict,
    filepath: str = "/content/vae_checkpoint.pth",
) -> None:
    """Speichert Modell, Optimizer, Epoche UND die komplette Historie."""
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,  # <-- NEU: Die Kurven werden mitgespeichert
    }
    torch.save(checkpoint, filepath)


def load_checkpoint(
    model: torch.nn.Module,
    filepath: str = "/content/vae_checkpoint.pth",
    optimizer: torch.optim.Optimizer | None = None,
    freeze: bool = False,
    device: torch.device = torch.device("cpu"),
) -> tuple[int, dict]:
    """Lädt das Modell und gibt die letzte Epoche sowie die Historie zurück."""
    if not os.path.exists(filepath):
        print(f"⚠️ Keine Datei unter {filepath} gefunden. Starte bei Epoche 0.")
        # Wenn wir frisch starten, geben wir eine leere Historie zurück
        empty_history: dict[str, list] = {
            "train_loss": [],
            "val_loss": [],
            "recon_loss": [],
            "kl_loss": [],
            "grad_norm": [],
            "weight_norm": [],
            "reconstructions": [],
        }
        return 0, empty_history

    checkpoint = torch.load(
        filepath, map_location=device, weights_only=False
    )  # weights_only=False wegen des dicts!
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    epoch = checkpoint.get("epoch", 0)
    history = checkpoint.get(
        "history",
        {
            "train_loss": [],
            "val_loss": [],
            "recon_loss": [],
            "kl_loss": [],
            "grad_norm": [],
            "weight_norm": [],
            "reconstructions": [],
        },
    )

    if freeze:
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        print(f"🧊 Modell (Epoche {epoch}) EINGEFROREN geladen.")
    else:
        model.train()
        for param in model.parameters():
            param.requires_grad = True
        print(f"🔥 Modell (Epoche {epoch}) zum WEITERTRAINIEREN geladen.")

    return epoch, history


def train_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    current_epoch: int,
) -> tuple[float, float, float, float]:
    """Führt genau eine Trainingsepoche aus und gibt die Durchschnitts-Losses zurück."""
    model.train()
    train_loss_sum: float = 0.0
    recon_loss_sum: float = 0.0
    kl_loss_sum: float = 0.0
    grad_norm_sum: float = 0.0

    pbar = tqdm(dataloader, desc=f"Epoch {current_epoch} [Train]")

    for batch_images in pbar:
        batch_images = batch_images.to(device)
        optimizer.zero_grad()

        reconstruction, mu, logvar = model(batch_images)

        loss, recon, kl = vae_loss_function_bce(reconstruction, batch_images, mu, logvar)

        loss.backward()

        # Gradient tracken
        if hasattr(model, "fc_mu") and model.fc_mu.weight.grad is not None:
            grad_norm_sum += float(torch.norm(model.fc_mu.weight.grad).item())

        optimizer.step()

        train_loss_sum += float(loss.item())
        recon_loss_sum += float(recon.item())
        kl_loss_sum += float(kl.item())
        pbar.set_postfix({"Loss": f"{loss.item():.2f}"})

    num_batches: int = len(dataloader)
    return (
        train_loss_sum / num_batches,
        recon_loss_sum / num_batches,
        kl_loss_sum / num_batches,
        grad_norm_sum / num_batches,
    )


def validate_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    """Führt die Validierung aus und gibt den Val-Loss zurück."""
    model.eval()
    val_loss_sum: float = 0.0

    with torch.no_grad():
        for batch_images in dataloader:
            batch_images = batch_images.to(device)
            reconstruction, mu, logvar = model(batch_images)

            loss, _, _ = vae_loss_function_bce(reconstruction, batch_images, mu, logvar)

            val_loss_sum += float(loss.item())

    return val_loss_sum / len(dataloader)


def extract_react_metrics(
    model: torch.nn.Module, fixed_test_image: torch.Tensor
) -> tuple[np.ndarray, float]:
    """Rekonstruiert das Testbild und misst die aktuelle Gewichtsnorm für das Frontend."""
    model.eval()
    with torch.no_grad():
        fixed_recon: torch.Tensor = model(fixed_test_image)[0]
        img_np: np.ndarray = fixed_recon.squeeze(0).cpu().permute(1, 2, 0).numpy()
        img_uint8: np.ndarray = (img_np * 255.0).astype(np.uint8)

        weight_norm: float = 0.0
        if hasattr(model, "fc_mu"):
            weight_norm = float(torch.norm(model.fc_mu.weight.data).item())

    return img_uint8, weight_norm


def export_react_history(
    history: dict[str, list[Any]], fixed_test_image: torch.Tensor, filepath: str
) -> None:
    """Speichert die gesammelte Historie als komprimiertes Numpy-Archiv."""
    np.savez_compressed(
        filepath,
        images=np.array(history["reconstructions"]),
        weight_norms=np.array(history["weight_norm"]),
        grad_norms=np.array(history["grad_norm"]),
        train_loss=np.array(history["train_loss"]),
        recon_loss=np.array(history["recon_loss"]),
        kl_loss=np.array(history["kl_loss"]),
        val_loss=np.array(history["val_loss"]),
        original_image=(fixed_test_image.squeeze(0).cpu().permute(1, 2, 0).numpy() * 255).astype(
            np.uint8
        ),
    )
    print(f"Export für React erfolgreich gespeichert: {os.path.basename(filepath)}")


def train_world_model(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    writer: SummaryWriter,
    history: dict[str, list[Any]],
    epochs_to_run: int = 10,
    save_dir: str = "/content",
) -> dict[str, list[Any]]:
    """Hauptschleife für das Training des VAE World Models."""

    checkpoint_path: str = os.path.join(save_dir, "vae_checkpoint.pth")
    best_model_path: str = os.path.join(save_dir, "vae_best.pth")
    react_export_path: str = os.path.join(save_dir, "react_vae_evolution.npz")

    start_epoch: int = len(history["train_loss"])

    fixed_batch = next(iter(val_loader))
    fixed_test_image: torch.Tensor = fixed_batch[0].unsqueeze(0).to(device)

    best_val_loss: float = float("inf")
    if len(history["val_loss"]) > 0:
        best_val_loss = min(history["val_loss"])

    try:
        for epoch_offset in range(epochs_to_run):
            current_epoch: int = start_epoch + epoch_offset + 1

            train_loss, recon_loss, kl_loss, grad_norm = train_epoch(
                model, train_loader, optimizer, device, current_epoch
            )

            img_uint8, weight_norm = extract_react_metrics(model, fixed_test_image)

            val_loss = validate_epoch(model, val_loader, device)

            history["train_loss"].append(train_loss)
            history["recon_loss"].append(recon_loss)
            history["kl_loss"].append(kl_loss)
            history["grad_norm"].append(grad_norm)
            history["val_loss"].append(val_loss)
            history["reconstructions"].append(img_uint8)
            history["weight_norm"].append(weight_norm)

            writer.add_scalar("Loss/Train", train_loss, current_epoch)
            writer.add_scalar("Loss/Validation", val_loss, current_epoch)
            writer.add_scalar("ELBO/Reconstruction_BCE", recon_loss, current_epoch)
            writer.add_scalar("ELBO/KL_Divergence", kl_loss, current_epoch)
            writer.add_scalar("Norm/Gradient", grad_norm, current_epoch)
            writer.add_scalar("Norm/Weight", weight_norm, current_epoch)

            if current_epoch % 2 == 0:
                with torch.no_grad():
                    comparison = torchvision.utils.make_grid(
                        [fixed_test_image.squeeze(0), model(fixed_test_image)[0].squeeze(0)]
                    )
                    writer.add_image("Original vs. VAE", comparison, current_epoch)

            save_checkpoint(model, optimizer, current_epoch, history, checkpoint_path)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, optimizer, current_epoch, history, best_model_path)
                print(f"🌟 Neues bestes Modell in Epoche {current_epoch} gespeichert!")

            export_react_history(history, fixed_test_image, react_export_path)

            writer.flush()

    except KeyboardInterrupt:
        print(f"\n⏸️ Training manuell in Epoche {current_epoch} pausiert!")
        print("Speichere den aktuellen Stand und beende den Prozess sicher...")

    save_checkpoint(model, optimizer, current_epoch, history, checkpoint_path)
    export_react_history(history, fixed_test_image, react_export_path)

    return history


def plot_latent_walk(
    model: torch.nn.Module, dataloader: DataLoader, device: torch.device, steps: int = 8
) -> Figure:
    model.eval()

    # Wir iterieren den DataLoader genau einmal, um einen Batch zu holen
    batch: torch.Tensor = next(iter(dataloader))

    # Erstes und letztes Bild des Batches nehmen (Shape: 1, 3, 64, 64)
    img_a: torch.Tensor = batch[0].unsqueeze(0).to(device)
    img_b: torch.Tensor = batch[-1].unsqueeze(0).to(device)

    with torch.no_grad():
        # Encodieren
        mu_a: torch.Tensor
        logvar_a: torch.Tensor
        mu_b: torch.Tensor
        logvar_b: torch.Tensor

        mu_a, logvar_a = model.encode(
            img_a
        )  # Wichtig: Encode vom CoordConv erwartet (1, 3, 64, 64)
        mu_b, logvar_b = model.encode(img_b)

        z_a: torch.Tensor = mu_a
        z_b: torch.Tensor = mu_b

        # Liste für die interpolierten Vektoren
        z_walk: list[torch.Tensor] = []

        alpha: float
        for alpha in np.linspace(0.0, 1.0, steps):
            # Lineare Interpolation zwischen z_a und z_b
            z_step: torch.Tensor = torch.lerp(z_a, z_b, float(alpha))
            z_walk.append(z_step)

        z_walk_tensor: torch.Tensor = torch.cat(z_walk, dim=0)
        reconstructions: torch.Tensor = model.decode(z_walk_tensor)

    images_np: np.ndarray = reconstructions.cpu().permute(0, 2, 3, 1).numpy()

    fig = Figure(figsize=(15, 3))
    axes = fig.subplots(1, steps)
    fig.suptitle("Latent Walk: Transformation von Bild A zu Bild B", fontsize=16)

    i: int
    for i in range(steps):
        axes[i].imshow(images_np[i])
        axes[i].axis("off")
        if i == 0:
            axes[i].set_title("Bild A (Start)")
        if i == steps - 1:
            axes[i].set_title("Bild B (Ziel)")

    fig.tight_layout()

    return fig


def visualize_reconstructions(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    num_images: int = 5,
) -> Figure:
    # 1. Evaluationsmodus aktivieren (wichtig, schaltet Gradientenberechnung ab)
    model.eval()

    # 2. Einen einzigen Batch aus dem DataLoader holen
    batch: torch.Tensor = next(iter(dataloader))
    images: torch.Tensor = batch[:num_images].to(device)

    # 3. Vorhersagen (ohne Gradienten für mehr Speed)
    with torch.no_grad():
        reconstructions, mu, logvar = model(images)

    # 4. Tensoren für matplotlib vorbereiten: (Batch, C, H, W) -> (Batch, H, W, C)
    images_np: np.ndarray = images.cpu().permute(0, 2, 3, 1).numpy()
    recons_np: np.ndarray = reconstructions.cpu().permute(0, 2, 3, 1).numpy()

    # 5. Plotten
    fig = Figure(figsize=(6, 2 * num_images))
    axes = fig.subplots(nrows=num_images, ncols=2)
    fig.suptitle("Links: Original | Rechts: VAE Rekonstruktion", fontsize=14)

    for i in range(num_images):
        # Original
        axes[i, 0].imshow(images_np[i])
        axes[i, 0].axis("off")
        # Rekonstruktion
        axes[i, 1].imshow(recons_np[i])
        axes[i, 1].axis("off")

    fig.tight_layout()
    return fig


class PCALatentExplorer:
    """Berechnet die PCA auf dem Latent-Space und generiert Bilder aus PCA-Koordinaten."""

    def __init__(self, model: torch.nn.Module, device: torch.device, n_components: int = 5):
        self.model = model
        self.device = device
        self.n_components = n_components
        self.pca = PCA(n_components=n_components)
        self.std_devs: list[float] = []

    def fit(self, dataloader: DataLoader, max_batches: int = 10) -> list[float]:
        """Fittet die PCA und gibt die Standardabweichungen der Komponenten zurück."""
        print("Sammle Latent Vectors für PCA-Analyse...")
        self.model.eval()

        z_list: list[np.ndarray] = []
        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i > max_batches:
                    break
                # Falls batch ein Tuple (img, label) ist:
                img = batch[0] if isinstance(batch, (list, tuple)) else batch
                _, mu, _ = self.model(img.to(self.device))
                z_list.append(mu.cpu().numpy())

        z_array = np.vstack(z_list)
        self.pca.fit(z_array)

        # Standardabweichungen für die Slider-Grenzen berechnen
        self.std_devs = [float(x) for x in np.sqrt(self.pca.explained_variance_)]

        return self.std_devs

    def generate_image(self, pca_values: list[float], img_size: int = 400) -> Image.Image:
        """Wandelt PCA-Werte in ein dekodiertes PIL-Bild um."""
        pca_arr = np.array([pca_values])
        z_reconstructed = self.pca.inverse_transform(pca_arr)
        z_tensor = torch.tensor(z_reconstructed, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            img_tensor = self.model.decode(z_tensor)

        # PyTorch -> Numpy -> PIL
        img_np = img_tensor.squeeze(0).cpu().permute(1, 2, 0).numpy()
        img_uint8 = (img_np * 255.0).astype(np.uint8)

        pil_img = Image.fromarray(img_uint8)
        return pil_img.resize((img_size, img_size), Image.NEAREST)


def bake_latent_dataset(
    vae: torch.nn.Module,
    source_dir: str = "data",  # Ordner mit deinen alten Rollouts
    target_dir: str = "latent_data",  # Hier landen die neuen z-Vektoren
    batch_size: int = 128,
    device: str = "cpu",
) -> None:
    os.makedirs(target_dir, exist_ok=True)
    rollout_files = list(Path(source_dir).glob("*.npz"))

    print(f"Starte Konvertierung von {len(rollout_files)} Episoden...")

    for file_path in tqdm(rollout_files):
        # 1. Originale Episode laden
        data = np.load(file_path)
        # obs shape: (frames, height, width, channels)
        obs = data["obs"]
        actions = data["actions"]

        # 2. Bilder für PyTorch vorbereiten (C, H, W) und normalisieren
        obs_tensor = torch.tensor(obs, dtype=torch.float32) / 255.0
        obs_tensor = obs_tensor.permute(0, 3, 1, 2)

        # 3. Batch-weise durch den VAE jagen (um RAM zu sparen)
        z_list = []
        with torch.no_grad():
            for i in range(0, len(obs_tensor), batch_size):
                batch = obs_tensor[i : i + batch_size].to(device)

                # Wir wollen nur MU (den Mittelwert des Latent Space)
                mu, _ = vae.encode(batch)
                z_list.append(mu.cpu().numpy())

        # 4. Wieder zu einer kompletten Sequenz zusammensetzen
        z_sequence = np.concatenate(z_list, axis=0)

        # 5. Als neue kompakte Episode speichern
        target_file = Path(target_dir) / file_path.name
        np.savez_compressed(
            target_file,
            z=z_sequence,  # Shape: (frames, 32)
            actions=actions,  # Shape: (frames, 2)
        )


class _EncoderInference(nn.Module):
    """Interner Wrapper für den ONNX-Export des Encoders."""

    def __init__(self, vae: nn.Module):
        super().__init__()
        self.vae = vae

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = self.vae.encode(x)
        return mu, logvar


class _DecoderInference(nn.Module):
    """Interner Wrapper für den ONNX-Export des Decoders."""

    def __init__(self, vae: nn.Module):
        super().__init__()
        self.vae = vae

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.vae.decode(z)


def export_web_assets(
    vae: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    latent_dim: int,
    out_dir: str = "/content/export",
    img_size: int = 64,
    img_channels: int = 3,
    n_pca_components: int = 2,
) -> None:
    """
    Exportiert das VAE-Modell (Encoder & Decoder) als ONNX und berechnet
    die PCA-Parameter für die Web-Visualisierung.
    """
    # 1. Output-Ordner sicherstellen
    os.makedirs(out_dir, exist_ok=True)
    enc_path = os.path.join(out_dir, "vae_encoder.onnx")
    dec_path = os.path.join(out_dir, "vae_decoder.onnx")
    pca_path = os.path.join(out_dir, "pca_params.json")

    print(f"Starte Export nach '{out_dir}/' ...")

    # 2. Modelle in den Inference-Modus setzen
    encoder_inf = _EncoderInference(vae).to(device).eval()
    decoder_inf = _DecoderInference(vae).to(device).eval()

    # 3. ONNX EXPORT
    dummy_img = torch.randn(1, img_channels, img_size, img_size).to(device)
    dummy_z = torch.randn(1, latent_dim).to(device)

    print("Exportiere Encoder...")
    torch.onnx.export(
        encoder_inf,
        dummy_img,
        enc_path,
        export_params=True,
        opset_version=14,
        input_names=["input_image"],
        output_names=["latent_mu", "latent_logvar"],
    )

    print("Exportiere Decoder...")
    torch.onnx.export(
        decoder_inf,
        dummy_z,
        dec_path,
        export_params=True,
        opset_version=14,
        input_names=["latent_z"],
        output_names=["reconstruction"],
    )

    # 4. PCA-PARAMETER EXPORTIEREN
    print("Sammle Latent Vectors für PCA...")
    z_list: list[np.ndarray] = []

    with torch.no_grad():
        for batch in dataloader:
            # Check falls der Dataloader Tuples (data, label) zurückgibt
            img = batch[0] if isinstance(batch, (list, tuple)) else batch
            mu, _ = vae.encode(img.to(device))
            z_list.append(mu.cpu().numpy())

    z_array = np.vstack(z_list)
    pca = PCA(n_components=n_pca_components)
    pca.fit(z_array)

    pca_params = {"mean": pca.mean_.tolist(), "components": pca.components_.tolist()}

    with open(pca_path, "w") as f:
        json.dump(pca_params, f)

    # 5. ONNX SINGLE-FILE CLEANUP
    # ONNX erstellt nur dann .data Dateien, wenn das Modell sehr groß ist oder
    # es explizit gefordert wurde. Wir checken, ob sie existieren, bevor wir mergen.
    for model_path in [enc_path, dec_path]:
        data_path = f"{model_path}.data"
        if os.path.exists(data_path):
            print(f"Verschmelze externe Daten für {os.path.basename(model_path)}...")
            model = onnx.load(model_path, load_external_data=True)
            onnx.save_model(model, model_path, save_as_external_data=False)
            os.remove(data_path)

    print("✅ Export abgeschlossen! Die Dateien sind bereit für React.")
