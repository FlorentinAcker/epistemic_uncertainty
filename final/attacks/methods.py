import torch
import torch.nn as nn 
import torch.optim as optim
import torch.nn.functional as F

import numpy as np
import time
import random

from train import train, evaluate_from_probs


def deep_ensemble_probs_once(model_class, train_loader, test_loader,
                             M_members=5, n_epochs=5, lr=1e-3, device=torch.device("cpu")):
    """
    Train a Deep Ensemble once and return its predictive probabilities on the test set.

    For each of the M_members ensemble members, this function:
    - instantiates a fresh model from model_class,
    - trains it on train_loader for n_epochs with a CrossEntropyLoss and Adam optimizer,
    - computes class probabilities on test_loader via softmax.

    It then averages the probabilities across ensemble members to form the
    ensemble predictive distribution.

    Parameters
    ----------
    model_class : callable
        Class or factory that returns an uninitialized nn.Module (e.g., CNN).
    train_loader : DataLoader
        DataLoader for the training set.
    test_loader : DataLoader
        DataLoader for the test set.
    M_members : int, optional
        Number of ensemble members to train and average, by default 5.
    n_epochs : int, optional
        Number of training epochs per ensemble member, by default 5.
    lr : float, optional
        Learning rate for the Adam optimizer, by default 1e-3.
    device : str, optional
        Device identifier (e.g. "cuda" or "cpu"), by default "cuda".

    Returns
    -------
    probs_ens : torch.Tensor
        Ensemble predictive probabilities of shape (N_test, C).
    labels_all : torch.Tensor
        Ground-truth labels of shape (N_test,).
    """
    first = True
    probs_sum = torch.tensor(0.)
    labels_all = torch.tensor([])

    for m in range(M_members):
        model = model_class().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)

        _ = train(model, train_loader, optimizer, criterion,
                  num_epochs=n_epochs, device=device, verbose=False)

        model.eval()
        all_probs = []
        all_labels = []
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs = inputs.to(device)
                logits = model(inputs)
                probs = F.softmax(logits, dim=1)
                all_probs.append(probs.cpu())
                all_labels.append(targets.cpu())

        probs_m = torch.cat(all_probs, dim=0)    # (N,C)
        labels_m = torch.cat(all_labels, dim=0)  # (N,)

        if first:
            probs_sum = probs_m
            labels_all = labels_m
            first = False
        else:
            probs_sum += probs_m

    probs_ens = probs_sum / M_members           # (N,C)
    return probs_ens, labels_all


def set_seed(seed):
    """
    Set all relevant random seeds for reproducible experiments.

    Parameters
    ----------
    seed : int
        Seed value to use for Python's random, NumPy, and PyTorch RNGs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def deep_ensemble_stats(model_class, train_loader, test_loader,
                        M_members=5,
                        K_runs=10,
                        n_epochs=5,
                        lr=1e-3,
                        device=torch.device("cpu"),
                        verbose=True):
    """
    Compute mean and standard deviation of Deep Ensemble metrics over multiple runs.

    Each run consists of:
    - training a Deep Ensemble with M_members models,
    - computing ensemble predictive probabilities on the test set,
    - evaluating accuracy, NLL, and ECE via evaluate_from_probs.

    This function repeats the procedure K_runs times (with different seeds)
    and returns the mean and standard deviation of each metric.

    Parameters
    ----------
    model_class : callable
        Class or factory that returns an uninitialized nn.Module (e.g., CNN).
    train_loader : DataLoader
        DataLoader for the training set.
    test_loader : DataLoader
        DataLoader for the test set.
    M_members : int, optional
        Number of models per ensemble run, by default 5.
    K_runs : int, optional
        Number of independent ensemble runs (seeds), by default 10.
    n_epochs : int, optional
        Number of training epochs per ensemble member, by default 5.
    lr : float, optional
        Learning rate for the Adam optimizer, by default 1e-3.
    device : str, optional
        Device identifier (e.g. "cuda" or "cpu"), by default "cuda".
    verbose : bool, optional
        If True, print progress and metrics for each run, by default True.

    Returns
    -------
    (acc_mean, acc_std) : tuple[float, float]
        Mean and sample standard deviation (ddof=1) of accuracy over runs.
    (nll_mean, nll_std) : tuple[float, float]
        Mean and sample standard deviation of NLL over runs.
    (ece_mean, ece_std) : tuple[float, float]
        Mean and sample standard deviation of ECE over runs.
    """
    accs, nlls, eces = [], [], []
    start = time.time()

    N_test = len(test_loader.dataset)
    probs_vect = torch.zeros((N_test, K_runs, 10))

    for k in range(K_runs):
        set_seed(k)
        probs_ens, labels = deep_ensemble_probs_once(
            model_class, train_loader, test_loader,
            M_members=M_members, n_epochs=n_epochs, lr=lr, device=device
        )

        probs_vect[:, k, :] = probs_ens 

        acc, nll, ece = evaluate_from_probs(probs_ens, labels)
        accs.append(acc); nlls.append(nll); eces.append(ece)

        if verbose:
            end = time.time()
            print(f"Ensemble run {k+1}/{K_runs} "
                  f"- acc={acc:.4f}, nll={nll:.4f}, ece={ece:.4f} "
                  f"({end-start:.2f}s)")
            start = time.time()

    accs = np.array(accs); nlls = np.array(nlls); eces = np.array(eces)

    return (
        (accs.mean(), accs.std(ddof=1)),
        (nlls.mean(), nlls.std(ddof=1)),
        (eces.mean(), eces.std(ddof=1)),
        separates_entropy(probs_vect),
    )


def mc_dropout_probs_once(model_class, train_loader, test_loader,
                          T=20, n_epochs=5, lr=1e-3, device=torch.device("cpu")):
    """
    Train a single model with dropout and compute MC-Dropout predictive probabilities.

    This function:
    - instantiates and trains a model from model_class on train_loader,
    - at test time, performs T stochastic forward passes with dropout enabled,
    - averages the resulting class probabilities for each input.

    Parameters
    ----------
    model_class : callable
        Class or factory that returns an nn.Module with dropout layers.
    train_loader : DataLoader
        DataLoader for the training set.
    test_loader : DataLoader
        DataLoader for the test set.
    T : int, optional
        Number of Monte Carlo samples (stochastic forward passes) per input,
        by default 20.
    n_epochs : int, optional
        Number of training epochs, by default 5.
    lr : float, optional
        Learning rate for the Adam optimizer, by default 1e-3.
    device : str, optional
        Device identifier (e.g. "cuda" or "cpu"), by default "cuda".

    Returns
    -------
    probs_MC : torch.Tensor
        MC-Dropout predictive probabilities of shape (N_test, C).
    labels : torch.Tensor
        Ground-truth labels of shape (N_test,).
    """
    model = model_class().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    _ = train(model, train_loader, optimizer, criterion,
              num_epochs=n_epochs, device=device, verbose=False)

    # Enable dropout at test time for MC sampling
    model.train()

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)

            probs_sum = 0.0
            for _ in range(T):
                logits = model(inputs)          # (B,C)
                probs = F.softmax(logits, dim=1)
                probs_sum += probs

            probs_mean = (probs_sum / T) # (B,C)
            all_probs.append(probs_mean)
            all_labels.append(targets.cpu())

    probs_MC = torch.cat(all_probs, dim=0)      # (N,C)
    labels = torch.cat(all_labels, dim=0)       # (N,)
    return probs_MC, labels

def entropy(p):
    """
    Returns the entropy of a probability distribution"""
    return - (p * torch.log(p)).sum(dim=-1)

def separates_entropy(probs_vect):
    """
    Separates the entropy between the total entropy, the aleatoric entropy and the 
    epistemic entropy
    Parameters
    ----------
    probs_vect : torch.tensor (N_batch, N_runs, 10)
    
    Returns
    -------
    (H_tot, H_alea, H_epis) : torch.float32
    """
    p_hat = probs_vect.mean(axis=1)
    H_tot = entropy(p_hat)
    H_alea = (entropy(probs_vect).mean(axis=1))
    H_epis = H_tot - H_alea 

    return (H_tot, H_alea, H_epis)



def mc_dropout_stats(model_class, train_loader, test_loader,
                     T=20,
                     K_runs=10,
                     n_epochs=5,
                     lr=1e-3,
                     device=torch.device("cpu"),
                     verbose=True):
    """
    Compute mean and standard deviation of MC-Dropout metrics over multiple runs.

    Each run consists of:
    - training a single model with dropout on train_loader,
    - computing MC-Dropout predictive probabilities on the test set via T samples,
    - evaluating accuracy, NLL, and ECE via evaluate_from_probs.

    This function repeats the procedure K_runs times (with different seeds)
    and returns the mean and standard deviation of each metric.

    Parameters
    ----------
    model_class : callable
        Class or factory that returns an nn.Module with dropout layers.
    train_loader : DataLoader
        DataLoader for the training set.
    test_loader : DataLoader
        DataLoader for the test set.
    T : int, optional
        Number of Monte Carlo samples per input, by default 20.
    K_runs : int, optional
        Number of independent runs (seeds), by default 10.
    n_epochs : int, optional
        Number of training epochs per run, by default 5.
    lr : float, optional
        Learning rate for the Adam optimizer, by default 1e-3.
    device : str, optional
        Device identifier (e.g. "cuda" or "cpu"), by default "cuda".
    verbose : bool, optional
        If True, print progress and metrics for each run, by default True.

    Returns
    -------
    (acc_mean, acc_std) : tuple[float, float]
        Mean and sample standard deviation (ddof=1) of accuracy over runs.
    (nll_mean, nll_std) : tuple[float, float]
        Mean and sample standard deviation of NLL over runs.
    (ece_mean, ece_std) : tuple[float, float]
        Mean and sample standard deviation of ECE over runs.
    """
    accs, nlls, eces = [], [], []
    start = time.time()

    N_test = len(test_loader.dataset)

    probs_vect = torch.zeros((N_test, K_runs, 10))

    for k in range(K_runs):
        set_seed(k)
        probs_MC, labels = mc_dropout_probs_once(
            model_class, train_loader, test_loader,
            T=T, n_epochs=n_epochs, lr=lr, device=device
        )
        probs_vect[:, k, :] = probs_MC
        acc, nll, ece = evaluate_from_probs(probs_MC, labels)
        accs.append(acc); nlls.append(nll); eces.append(ece)

        if verbose:
            end = time.time()
            print(f"MC-Dropout run {k+1}/{K_runs} "
                  f"- acc={acc:.4f}, nll={nll:.4f}, ece={ece:.4f} "
                  f"({end-start:.2f}s)")
            start = time.time()
    


    accs = np.array(accs); nlls = np.array(nlls); eces = np.array(eces)

    return (
        (accs.mean(), accs.std(ddof=1)),
        (nlls.mean(), nlls.std(ddof=1)),
        (eces.mean(), eces.std(ddof=1)),
        separates_entropy(probs_vect),
        
    )

# %%
