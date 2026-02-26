import torch
import torch.nn.functional as F

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.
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

def compute_ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> float:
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

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.
    correct = 0
    total = 0 

    N_batch = len(loader.dataset)
    probs = torch.zeros((N_batch, 10))
    labels = torch.zeros(N_batch)

    with torch.no_grad():
        idx = 0
        for inputs, targets in loader:
            mb_size = inputs.shape[0]
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            probs[idx:idx+mb_size, :] = F.softmax(outputs, dim=1)
            loss = criterion(outputs, targets)
            labels[idx:idx+mb_size] = targets

            running_loss += loss.item() * inputs.size(0)

            _, preds = outputs.max(1) 
            correct += preds.eq(targets).sum().item()
            total += targets.size(0)

            idx += mb_size

        epoch_loss = running_loss / total 
        epoch_acc = correct / total 

        ece = compute_ece(probs, labels,)

    return epoch_acc, epoch_loss, ece
    
    
def train(model, loader, optimizer, criterion, num_epochs, device, verbose=True):
    hist = []

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(model, loader, optimizer, criterion, device)
        if verbose:
            print(f"Epoch {epoch+1}/{num_epochs} "
                f" - train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}")
        hist.append(train_loss)
    return hist