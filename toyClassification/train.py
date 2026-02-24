import torch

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

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.
    correct = 0
    total = 0 

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * inputs.size(0)

            _, preds = outputs.max(1) 
            correct += preds.eq(targets).sum().item()
            total += targets.size(0)

        epoch_loss = running_loss / total 
        epoch_acc = correct / total 
        return epoch_loss, epoch_acc 
    
def train(model, loader, optimizer, criterion, num_epochs, device):
    hist = []

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(model, loader, optimizer, criterion, device)
        print(f"Epoch {epoch+1}/{num_epochs} "
            f" - train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}")
        hist.append(train_loss)
    return hist