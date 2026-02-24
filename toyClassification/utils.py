import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt


def get_mnist_dataloaders(batch_size=64, augment=True, val_ratio=0.1, root="data"):
    if augment:
        transform_train = transforms.Compose([
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
    else:
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(root=root, train=True, download=True, transform=transform_train)
    test_dataset = datasets.MNIST(root=root, train=False, download=True, transform=transform_test)

    n_train = len(train_dataset)
    n_val = int(val_ratio * n_train)
    n_train_final = n_train - n_val
    train_set, val_set = random_split(train_dataset, [n_train_final, n_val])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


def compute_nll(pi_hat: torch.Tensor, labels: torch.Tensor) -> float:
    idx = torch.arange(labels.size(0))
    true_probs = pi_hat[idx, labels]
    nll = -true_probs.clamp(min=1e-12).log().mean().item()
    return nll


def compute_ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    confidences, predictions = probs.max(dim=1)
    accuracies = (predictions == labels).float()

    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for b in range(n_bins):
        lower = bin_boundaries[b]
        upper = bin_boundaries[b + 1]
        in_bin = (confidences >= lower) & (confidences < upper)
        prop_in_bin = in_bin.float().mean().item()
        if prop_in_bin > 0:
            acc_in_bin = accuracies[in_bin].mean().item()
            conf_in_bin = confidences[in_bin].mean().item()
            ece += prop_in_bin * abs(acc_in_bin - conf_in_bin)
    return ece


def mixture_uncertainty_from_members(member_probs: torch.Tensor):
    pi_hat = member_probs.mean(dim=0)

    H_tot = torch.distributions.Categorical(probs=pi_hat).entropy()

    entropies_members = torch.distributions.Categorical(probs=member_probs).entropy()
    H_alea = entropies_members.mean(dim=0)

    H_epis = H_tot - H_alea

    return pi_hat, H_tot, H_alea, H_epis


def plot_uncert_histograms(H_tot: torch.Tensor,
                           H_epis: torch.Tensor,
                           y_pred: torch.Tensor,
                           labels: torch.Tensor,
                           max_val_tot: float = 0.5,
                           max_val_epis: float = 0.02,
                           bins: int = 40,
                           title_prefix: str = ""):
    correct_mask = (y_pred == labels)
    wrong_mask = ~correct_mask

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)

    axes[0].hist(H_tot[correct_mask].numpy(), bins=bins, range=(0, max_val_tot),
                 density=True, alpha=0.8, color="C0")
    axes[0].set_title("Correct")
    axes[0].set_xlabel("H_total")
    axes[0].set_ylabel("Density")

    axes[1].hist(H_tot[wrong_mask].numpy(), bins=bins, range=(0, max_val_tot),
                 density=True, alpha=0.8, color="C1")
    axes[1].set_title("Incorrect")
    axes[1].set_xlabel("H_total")

    plt.suptitle(f"{title_prefix} Entropie totale – distributions séparées")
    plt.tight_layout()
    plt.show()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)

    axes[0].hist(H_epis[correct_mask].numpy(), bins=bins, range=(0, max_val_epis),
                 density=True, alpha=0.8, color="C0")
    axes[0].set_title("Correct")
    axes[0].set_xlabel("H_epistemic")
    axes[0].set_ylabel("Density")

    axes[1].hist(H_epis[wrong_mask].numpy(), bins=bins, range=(0, max_val_epis),
                 density=True, alpha=0.8, color="C1")
    axes[1].set_title("Incorrect")
    axes[1].set_xlabel("H_epistemic")

    plt.suptitle(f"{title_prefix} Entropie épistémique – distributions séparées (zoom)")
    plt.tight_layout()
    plt.show()


def plot_epistemic_boxplot(H_epis: torch.Tensor,
                           y_pred: torch.Tensor,
                           labels: torch.Tensor,
                           title_prefix: str = ""):
    correct_mask = (y_pred == labels)
    wrong_mask = ~correct_mask

    data = [
        H_epis[correct_mask].numpy(),
        H_epis[wrong_mask].numpy()
    ]

    plt.figure(figsize=(5, 4))
    plt.boxplot(data, showfliers=False)
    plt.ylabel("H_epistemic")
    plt.title(f"{title_prefix} Boxplot entropie épistémique")
    plt.tight_layout()
    plt.show()


def show_examples_by_epistemic(all_images: torch.Tensor,
                               all_labels: torch.Tensor,
                               y_pred: torch.Tensor,
                               H_tot: torch.Tensor,
                               H_alea: torch.Tensor,
                               H_epis: torch.Tensor,
                               n_show: int = 8,
                               high: bool = True,
                               title_prefix: str = ""):
    if high:
        _, idx_sorted = torch.sort(H_epis, descending=True)
        main_title = f"{title_prefix} Exemples à forte entropie épistémique"
    else:
        _, idx_sorted = torch.sort(H_epis, descending=False)
        main_title = f"{title_prefix} Exemples à faible entropie épistémique"

    plt.figure(figsize=(2 * n_show, 3))
    for k in range(n_show):
        idx = idx_sorted[k].item()
        img = all_images[idx].squeeze(0)
        true_label = all_labels[idx].item()
        pred_label = y_pred[idx].item()
        h_tot = H_tot[idx].item()
        h_alea = H_alea[idx].item()
        h_epis = H_epis[idx].item()

        plt.subplot(1, n_show, k + 1)
        plt.imshow(img.numpy(), cmap="gray")
        plt.axis("off")
        plt.title(f"T:{true_label}/P:{pred_label}\n"
                  f"Ht={h_tot:.2f}\nHa={h_alea:.2f}\nHe={h_epis:.2f}")

    plt.suptitle(main_title)
    plt.tight_layout()
    plt.show()
