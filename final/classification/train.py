import torch
import torch.nn.functional as F


def train_one_epoch(model, loader, optimizer, criterion, device):
    """
    Perform one supervised training epoch on a classification model.

    Parameters
    ----------
    model : nn.Module
        Model to train (put in training mode inside the function).
    loader : DataLoader
        DataLoader providing (inputs, targets) batches for training.
    optimizer : torch.optim.Optimizer
        Optimizer used to update model parameters.
    criterion : callable
        Loss function taking (logits, targets) and returning a scalar loss.
    device : str or torch.device
        Device on which to run the computations.

    Returns
    -------
    epoch_loss : float
        Average training loss over all samples in the loader.
    epoch_acc : float
        Average training accuracy over all samples in the loader.
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(targets).sum().item()
        total += targets.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc 


def compute_ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 20) -> float:
    """
    Compute the Expected Calibration Error (ECE) using top-label confidence.

    The predictions are binned according to their confidence, and ECE is the
    weighted average (by bin frequency) of the absolute difference between
    bin-wise accuracy and confidence.

    Parameters
    ----------
    probs : torch.Tensor
        Predicted class probabilities of shape (N, C).
    labels : torch.Tensor
        Ground-truth integer labels of shape (N,).
    n_bins : int, optional
        Number of confidence bins in [0, 1], by default 10.

    Returns
    -------
    float
        Expected Calibration Error in [0, 1] (lower is better calibrated).
    """
    probs = probs.cpu(); labels = labels.cpu()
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


def evaluate_from_probs(probs: torch.Tensor, labels: torch.Tensor):
    """
    Evaluate accuracy, negative log-likelihood, and ECE from probabilities.

    Parameters
    ----------
    probs : torch.Tensor
        Predicted class probabilities of shape (N, C).
    labels : torch.Tensor
        Ground-truth integer labels of shape (N,).

    Returns
    -------
    acc : float
        Average accuracy over all samples.
    nll : float
        Average negative log-likelihood (cross-entropy) computed from probs.
    ece : float
        Expected Calibration Error computed via `compute_ece`.
    """
    # Accuracy
    preds = probs.argmax(dim=1)
    acc = (preds.cpu() == labels.cpu()).float().mean().item()

    # NLL from probabilities
    eps = 1e-12
    probs_clamped = probs.clamp(min=eps)
    idx = torch.arange(labels.size(0))
    nll = -torch.log(probs_clamped[idx, labels]).mean().item()

    # ECE
    ece = compute_ece(probs, labels)

    return acc, nll, ece


def evaluate(model, loader, criterion, device, n_classes: int = 10):
    """
    Evaluate a classification model on a dataset using NLL, accuracy, and ECE.

    This function:
    - runs the model in evaluation mode over `loader`,
    - collects predictive probabilities for all samples,
    - delegates metric computation to `evaluate_from_probs`.

    Parameters
    ----------
    model : nn.Module
        Trained model to evaluate.
    loader : DataLoader
        DataLoader providing (inputs, targets) batches for evaluation.
    criterion : callable
        Loss function used during training (not used directly here,
        kept for interface consistency if needed).
    device : str or torch.device
        Device on which to run the computations.
    n_classes : int, optional
        Number of classes (dimension of the probability vector), by default 10.

    Returns
    -------
    acc : float
        Average accuracy over the dataset.
    nll : float
        Average negative log-likelihood computed from probabilities.
    ece : float
        Expected Calibration Error over the dataset.
    """
    model.eval()
    running_loss = 0.0
    total = 0

    N = len(loader.dataset)
    probs = torch.zeros((N, n_classes)).to(device)
    labels = torch.zeros(N, dtype=torch.long).to(device)

    with torch.no_grad():
        idx = 0
        for inputs, targets in loader:
            mb_size = inputs.shape[0]

            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)                  # logits (B,C)
            loss = criterion(outputs, targets)

            batch_probs = F.softmax(outputs, dim=1).cpu()
            probs[idx:idx + mb_size, :] = batch_probs
            labels[idx:idx + mb_size] = targets.cpu()

            running_loss += loss.item() * mb_size
            total += mb_size
            idx += mb_size

    # Metrics from probabilities
    acc, nll_from_probs, ece = evaluate_from_probs(probs, labels)

    return acc, nll_from_probs, ece


def train(model, loader, optimizer, criterion, num_epochs, device, verbose: bool = True):
    """
    Train a classification model for a given number of epochs.

    This is a thin wrapper around `train_one_epoch` that logs the training loss
    and returns the per-epoch loss history.

    Parameters
    ----------
    model : nn.Module
        Model to train.
    loader : DataLoader
        Training DataLoader.
    optimizer : torch.optim.Optimizer
        Optimizer used to update model parameters.
    criterion : callable
        Loss function used for training.
    num_epochs : int
        Number of training epochs.
    device : str or torch.device
        Device on which to run the training.
    verbose : bool, optional
        If True, print loss and accuracy at each epoch, by default True.

    Returns
    -------
    hist : list[float]
        List of training losses (one per epoch).
    """
    hist = []

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(model, loader, optimizer, criterion, device)
        if verbose:
            print(
                f"Epoch {epoch+1}/{num_epochs} "
                f" - train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}"
            )
        hist.append(train_loss)
    return hist
