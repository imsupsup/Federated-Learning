"""
Federated Learning Server
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import List, Dict, Optional, Tuple
import copy
import logging
import numpy as np
from .aggregation import get_aggregation_strategy


class FederatedServer:
    """
    Federated Learning Server that coordinates training
    """

    def __init__(
        self,
        global_model: nn.Module,
        device: torch.device,
        aggregation_strategy: str = 'fedavg',
        aggregation_kwargs: Optional[Dict] = None
    ):
        """
        Args:
            global_model: Global model to be trained
            device: Device to run computations on
            aggregation_strategy: Aggregation strategy ('fedavg', 'fedprox', 'fedadam')
            aggregation_kwargs: Additional arguments for aggregation strategy
        """
        self.global_model = global_model.to(device)
        self.device = device

        # Setup aggregation strategy
        if aggregation_kwargs is None:
            aggregation_kwargs = {}

        self.aggregation = get_aggregation_strategy(
            aggregation_strategy,
            **aggregation_kwargs
        )

        # Training history
        self.train_loss_history = []
        self.val_loss_history = []

        # Client management
        self.selected_clients = []
        self.client_weights = {}

        # Logger
        self.logger = logging.getLogger("FederatedServer")

    def select_clients(
        self,
        all_clients: List,
        num_clients: Optional[int] = None,
        fraction: float = 1.0,
        random_selection: bool = False
    ) -> List:
        """
        Select clients for this round

        Args:
            all_clients: List of all available clients
            num_clients: Number of clients to select (overrides fraction)
            fraction: Fraction of clients to select
            random_selection: Whether to randomly select clients

        Returns:
            List of selected clients
        """
        if num_clients is None:
            num_clients = max(1, int(len(all_clients) * fraction))

        if random_selection:
            indices = np.random.choice(
                len(all_clients),
                size=num_clients,
                replace=False
            )
            self.selected_clients = [all_clients[i] for i in indices]
        else:
            self.selected_clients = all_clients[:num_clients]

        self.logger.info(
            f"Selected {len(self.selected_clients)} clients out of {len(all_clients)}"
        )

        return self.selected_clients

    def distribute_model(self, clients: List) -> None:
        """
        Distribute global model to selected clients

        Args:
            clients: List of clients to send model to
        """
        global_state_dict = self.global_model.state_dict()

        for client in clients:
            # Send a copy of the global model state dict
            client.set_model_parameters(copy.deepcopy(global_state_dict))

        self.logger.debug(f"Distributed global model to {len(clients)} clients")

    def aggregate_models(
        self,
        client_models: List[nn.Module],
        client_weights: Optional[List[float]] = None
    ) -> None:
        """
        Aggregate client models into global model

        Args:
            client_models: List of trained client models
            client_weights: Weights for each client (e.g., dataset sizes)
        """
        self.global_model = self.aggregation.aggregate(
            self.global_model,
            client_models,
            client_weights
        )

        self.logger.debug(f"Aggregated {len(client_models)} client models")

    def train_round(
        self,
        clients: List,
        local_epochs: int = 1,
        client_fraction: float = 1.0,
        random_selection: bool = False
    ) -> Dict[str, float]:
        """
        Execute one round of federated training

        Args:
            clients: List of all clients
            local_epochs: Number of local training epochs
            client_fraction: Fraction of clients to select
            random_selection: Whether to randomly select clients

        Returns:
            Dictionary with training statistics
        """
        # Select clients
        selected_clients = self.select_clients(
            clients,
            fraction=client_fraction,
            random_selection=random_selection
        )

        # Distribute global model
        self.distribute_model(selected_clients)

        # Train on selected clients
        client_models = []
        client_losses = []
        client_sizes = []

        for client in selected_clients:
            # Train locally
            state_dict, avg_loss, num_samples = client.train(epochs=local_epochs)

            # Create a temporary model to hold client parameters
            client_model = copy.deepcopy(self.global_model)
            client_model.load_state_dict(state_dict)

            client_models.append(client_model)
            client_losses.append(avg_loss)
            client_sizes.append(num_samples)

        # Aggregate models
        self.aggregate_models(client_models, client_weights=client_sizes)

        # Calculate statistics
        avg_loss = np.average(client_losses, weights=client_sizes)
        total_samples = sum(client_sizes)

        stats = {
            'avg_train_loss': avg_loss,
            'num_clients': len(selected_clients),
            'total_samples': total_samples,
            'client_losses': client_losses,
            'client_sizes': client_sizes
        }

        self.train_loss_history.append(avg_loss)

        return stats

    def evaluate(
        self,
        dataloader: DataLoader,
        criterion: Optional[nn.Module] = None
    ) -> Dict[str, float]:
        """
        Evaluate global model

        Args:
            dataloader: DataLoader for evaluation
            criterion: Loss function (MSELoss if None)

        Returns:
            Dictionary with evaluation metrics
        """
        if criterion is None:
            criterion = nn.MSELoss()

        self.global_model.eval()

        total_loss = 0.0
        num_batches = 0
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for features, targets in dataloader:
                features = features.to(self.device)
                targets = targets.to(self.device)

                # Forward pass
                outputs = self.global_model(features)

                # Calculate loss
                loss = criterion(outputs, targets)

                total_loss += loss.item()
                num_batches += 1

                # Store for metrics calculation
                all_predictions.append(outputs.cpu())
                all_targets.append(targets.cpu())

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0

        # Concatenate all predictions and targets
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)

        # Calculate additional metrics
        mse = torch.mean((all_predictions - all_targets) ** 2).item()
        mae = torch.mean(torch.abs(all_predictions - all_targets)).item()
        rmse = np.sqrt(mse)

        # Calculate MAPE (Mean Absolute Percentage Error)
        # Avoid division by zero
        non_zero_mask = all_targets != 0
        if non_zero_mask.any():
            mape = torch.mean(
                torch.abs((all_targets[non_zero_mask] - all_predictions[non_zero_mask])
                         / all_targets[non_zero_mask])
            ).item() * 100
        else:
            mape = 0.0

        metrics = {
            'loss': avg_loss,
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'mape': mape,
            'num_samples': len(dataloader.dataset)
        }

        self.val_loss_history.append(avg_loss)

        return metrics

    def save_model(self, path: str):
        """
        Save global model

        Args:
            path: Path to save the model
        """
        torch.save({
            'model_state_dict': self.global_model.state_dict(),
            'train_loss_history': self.train_loss_history,
            'val_loss_history': self.val_loss_history
        }, path)

        self.logger.info(f"Model saved to {path}")

    def load_model(self, path: str):
        """
        Load global model

        Args:
            path: Path to load the model from
        """
        checkpoint = torch.load(path, map_location=self.device)

        self.global_model.load_state_dict(checkpoint['model_state_dict'])

        if 'train_loss_history' in checkpoint:
            self.train_loss_history = checkpoint['train_loss_history']

        if 'val_loss_history' in checkpoint:
            self.val_loss_history = checkpoint['val_loss_history']

        self.logger.info(f"Model loaded from {path}")

    def get_model(self) -> nn.Module:
        """Get the global model"""
        return self.global_model

    def get_training_history(self) -> Dict[str, List]:
        """Get training history"""
        return {
            'train_loss': self.train_loss_history,
            'val_loss': self.val_loss_history
        }

    def __repr__(self) -> str:
        return (
            f"FederatedServer(model={self.global_model.__class__.__name__}, "
            f"aggregation={self.aggregation.__class__.__name__})"
        )
