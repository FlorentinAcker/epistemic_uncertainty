import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split, TensorDataset
from torchvision import datasets, transforms

from methods import *

def generate_MNIST_data():
    """
    Downloads and splits the MNIST dataset into training, testing, and poisoning sets.
    
    Returns:
        tuple: (train_loader, test_loader, poison_loader) where poison_loader 
               has a batch size of 1 for individual image processing.
    """
    transform_train = transforms.Compose([
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(root="data", train=True, download=True, transform=transform_train)
    test_dataset = datasets.MNIST(root="data", train=False, download=True, transform=transform_test)
    
    N_test = len(test_dataset)
    # Split test set: 80% for standard testing, 20% for poisoning experiments
    test_ds, poison_ds = random_split(test_dataset, [int(.8*N_test), N_test - int(.8*N_test)])

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader  = DataLoader(test_ds, batch_size=64, shuffle=False)
    poison_loader = DataLoader(poison_ds, batch_size=1, shuffle=False)

    return train_loader, test_loader, poison_loader

def probs(model, image, device=torch.device("cpu")):
    """
    Computes the softmax probability distribution for a given input image.
    
    Args:
        model (nn.Module): The neural network model.
        image (torch.Tensor): Input image tensor.
        device (torch.device): Device where the model is located.
        
    Returns:
        torch.Tensor: Probability distribution on CPU.
    """
    model.eval()
    with torch.no_grad():
        logits = model(image.to(device))
        return F.softmax(logits, dim=1).cpu()

def poison_image(image, poisoned_target, model, eps=.5, N=1000):
    """
    Generates an adversarial example using a targeted Iterative-FGSM (L_inf) attack.
    
    Args:
        image (torch.Tensor): Original image tensor.
        poisoned_target (torch.Tensor): Target label for the attack.
        model (nn.Module): The model to attack.
        eps (float): Maximum perturbation budget.
        N (int): Number of iterations.
        
    Returns:
        torch.Tensor: The poisoned adversarial image.
    """
    neta = eps / N
    model.eval()
    x_adv = image.detach().clone()
    
    for i in range(N):
        x_adv.requires_grad_(True)
        logits = model(x_adv)
        loss = F.cross_entropy(logits, poisoned_target)
        
        model.zero_grad()
        loss.backward()

        with torch.no_grad():
            # Update image by moving in the opposite direction of the gradient sign
            x_adv = x_adv - neta * x_adv.grad.sign()
            # Note: Projecting back to the epsilon-ball would be done here if needed
            
        x_adv = x_adv.detach()

    return x_adv

def poison_images(model, poison_loader, N=250, eps=5., device=torch.device("cpu")):
    """
    Poisons an entire dataset by applying a targeted attack to each sample.
    
    Args:
        model (nn.Module): The model used to generate gradients.
        poison_loader (DataLoader): Loader with batch_size=1 containing images to poison.
        N (int): Number of iterations per image.
        eps (float): Perturbation budget.
        device (torch.device): Device for computation (CUDA/CPU).
        
    Returns:
        DataLoader: A new DataLoader containing the poisoned images and their original labels.
    """
    N_poison = len(poison_loader)
    targets = torch.zeros(N_poison, dtype=torch.long)
    poisoned_images = torch.zeros((N_poison, 1, 28, 28))
    
    print(f"Starting poisoning of {N_poison} images...")
    
    for i, (image, target) in enumerate(poison_loader):
        image, target = image.to(device), target.to(device)
        # Targeted attack: shift class by 1 (cyclical)
        poisoned_target = (target + 1) % 10
        
        adv_img = poison_image(image, poisoned_target, model, N=N, eps=eps)
        
        targets[i] = target.cpu()
        poisoned_images[i] = adv_img.cpu()
        
        if (i % 500) == 0 and i != 0:
            print(f"Progress: {i}/{N_poison} images poisoned")
            
    poisoned_dataset = TensorDataset(poisoned_images, targets)
    return DataLoader(poisoned_dataset, batch_size=32, shuffle=False)
