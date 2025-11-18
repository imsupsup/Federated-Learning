"""
Aggregation strategies for Federated Learning
"""

import torch
import torch.nn as nn
from typing import List, Dict, Optional
import copy


class FedAvg:
    """
    Federated Averaging (FedAvg) algorithm
    Reference: McMahan et al. 2017
    """

    def __init__(self, weighted: bool = True):
        """
        Args:
            weighted: Whether to use weighted averaging based on dataset size
        """
        self.weighted = weighted

    def aggregate(
        self,
        global_model: nn.Module,
        client_models: List[nn.Module],
        client_weights: Optional[List[float]] = None
    ) -> nn.Module:
        """
        Aggregate client models into global model

        Args:
            global_model: The global model to update
            client_models: List of client models
            client_weights: List of weights for each client (e.g., dataset sizes)

        Returns:
            Updated global model
        """
        if len(client_models) == 0:
            return global_model

        # Initialize weights
        if client_weights is None or not self.weighted:
            client_weights = [1.0] * len(client_models)

        # Normalize weights
        total_weight = sum(client_weights)
        client_weights = [w / total_weight for w in client_weights]

        # Get global model state dict
        global_state_dict = global_model.state_dict()

        # Aggregate parameters
        for key in global_state_dict.keys():
            # Initialize with zeros
            global_state_dict[key] = torch.zeros_like(global_state_dict[key])

            # Weighted sum of client parameters
            for client_model, weight in zip(client_models, client_weights):
                client_state_dict = client_model.state_dict()
                global_state_dict[key] += weight * client_state_dict[key]

        # Update global model
        global_model.load_state_dict(global_state_dict)

        return global_model

    def aggregate_gradients(
        self,
        global_model: nn.Module,
        client_gradients: List[Dict[str, torch.Tensor]],
        client_weights: Optional[List[float]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Aggregate client gradients

        Args:
            global_model: Global model
            client_gradients: List of gradient dictionaries from clients
            client_weights: List of weights for each client

        Returns:
            Aggregated gradients dictionary
        """
        if len(client_gradients) == 0:
            return {}

        if client_weights is None or not self.weighted:
            client_weights = [1.0] * len(client_gradients)

        total_weight = sum(client_weights)
        client_weights = [w / total_weight for w in client_weights]

        # Initialize aggregated gradients
        aggregated_grads = {}

        # Get parameter names from first client
        param_names = list(client_gradients[0].keys())

        for param_name in param_names:
            aggregated_grads[param_name] = torch.zeros_like(
                client_gradients[0][param_name]
            )

            # Weighted sum
            for client_grad, weight in zip(client_gradients, client_weights):
                aggregated_grads[param_name] += weight * client_grad[param_name]

        return aggregated_grads


class FedProx:
    """
    Federated Proximal (FedProx) algorithm
    Reference: Li et al. 2020

    Adds a proximal term to keep local models close to global model
    """

    def __init__(self, mu: float = 0.01, weighted: bool = True):
        """
        Args:
            mu: Proximal term coefficient
            weighted: Whether to use weighted averaging
        """
        self.mu = mu
        self.weighted = weighted
        self.fedavg = FedAvg(weighted=weighted)

    def aggregate(
        self,
        global_model: nn.Module,
        client_models: List[nn.Module],
        client_weights: Optional[List[float]] = None
    ) -> nn.Module:
        """
        Aggregate using FedAvg (same aggregation as FedAvg)
        The difference is in the client training with proximal term
        """
        return self.fedavg.aggregate(global_model, client_models, client_weights)

    def get_proximal_loss(
        self,
        local_model: nn.Module,
        global_model: nn.Module
    ) -> torch.Tensor:
        """
        Calculate proximal term: (mu/2) * ||w_local - w_global||^2

        Args:
            local_model: Local client model
            global_model: Global model

        Returns:
            Proximal loss term
        """
        proximal_term = 0.0

        for local_param, global_param in zip(
            local_model.parameters(),
            global_model.parameters()
        ):
            proximal_term += torch.sum((local_param - global_param) ** 2)

        return (self.mu / 2) * proximal_term


class FedAdam:
    """
    Federated Adam optimizer
    Uses adaptive learning rates for aggregation
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        weighted: bool = True
    ):
        """
        Args:
            learning_rate: Learning rate for server update
            beta1: Exponential decay rate for first moment
            beta2: Exponential decay rate for second moment
            epsilon: Small constant for numerical stability
            weighted: Whether to use weighted averaging
        """
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weighted = weighted

        self.m = {}  # First moment
        self.v = {}  # Second moment
        self.t = 0   # Time step

    def aggregate(
        self,
        global_model: nn.Module,
        client_models: List[nn.Module],
        client_weights: Optional[List[float]] = None
    ) -> nn.Module:
        """
        Aggregate using Adam optimizer

        Args:
            global_model: Global model to update
            client_models: List of client models
            client_weights: Weights for each client

        Returns:
            Updated global model
        """
        if len(client_models) == 0:
            return global_model

        if client_weights is None or not self.weighted:
            client_weights = [1.0] * len(client_models)

        total_weight = sum(client_weights)
        client_weights = [w / total_weight for w in client_weights]

        self.t += 1

        global_state_dict = global_model.state_dict()

        # Calculate pseudo-gradients (difference from global model)
        for key in global_state_dict.keys():
            pseudo_grad = torch.zeros_like(global_state_dict[key])

            for client_model, weight in zip(client_models, client_weights):
                client_state_dict = client_model.state_dict()
                pseudo_grad += weight * (global_state_dict[key] - client_state_dict[key])

            # Initialize moments if needed
            if key not in self.m:
                self.m[key] = torch.zeros_like(pseudo_grad)
                self.v[key] = torch.zeros_like(pseudo_grad)

            # Update biased first moment estimate
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * pseudo_grad

            # Update biased second raw moment estimate
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * (pseudo_grad ** 2)

            # Compute bias-corrected moment estimates
            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)

            # Update parameters
            global_state_dict[key] -= self.learning_rate * m_hat / (torch.sqrt(v_hat) + self.epsilon)

        global_model.load_state_dict(global_state_dict)

        return global_model


def get_aggregation_strategy(name: str, **kwargs):
    """
    Factory function to get aggregation strategy

    Args:
        name: Name of strategy ('fedavg', 'fedprox', 'fedadam')
        **kwargs: Additional arguments for the strategy

    Returns:
        Aggregation strategy instance
    """
    strategies = {
        'fedavg': FedAvg,
        'fedprox': FedProx,
        'fedadam': FedAdam
    }

    if name.lower() not in strategies:
        raise ValueError(f"Unknown aggregation strategy: {name}")

    return strategies[name.lower()](**kwargs)
