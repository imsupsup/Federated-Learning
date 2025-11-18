"""
Federated Learning Client
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple
import copy
import logging


class FederatedClient:
    """
    Federated Learning Client for local training
    """

    def __init__(
        self,
        client_id: str,
        model: nn.Module,
        dataloader: DataLoader,
        device: torch.device,
        learning_rate: float = 0.001,
        optimizer_type: str = 'adam',
        proximal_mu: float = 0.0
    ):
        """
        Args:
            client_id: Unique identifier for this client
            model: Neural network model
            dataloader: DataLoader for this client's data
            device: Device to run computations on
            learning_rate: Learning rate for optimizer
            optimizer_type: Type of optimizer ('adam', 'sgd', 'adamw')
            proximal_mu: Coefficient for FedProx proximal term
        """
        self.client_id = client_id
        self.model = model.to(device)
        self.dataloader = dataloader
        self.device = device
        self.learning_rate = learning_rate
        self.proximal_mu = proximal_mu

        # Setup optimizer
        self.optimizer = self._get_optimizer(optimizer_type)

        # Loss function
        self.criterion = nn.MSELoss()

        # Global model for FedProx
        self.global_model = None

        # Training statistics
        self.train_loss_history = []
        self.num_samples = len(dataloader.dataset)

        # Logger
        self.logger = logging.getLogger(f"Client-{client_id}")

    def _get_optimizer(self, optimizer_type: str):
        """Get optimizer based on type"""
        if optimizer_type.lower() == 'adam':
            return optim.Adam(self.model.parameters(), lr=self.learning_rate)
        elif optimizer_type.lower() == 'sgd':
            return optim.SGD(
                self.model.parameters(),
                lr=self.learning_rate,
                momentum=0.9
            )
        elif optimizer_type.lower() == 'adamw':
            return optim.AdamW(self.model.parameters(), lr=self.learning_rate)
        else:
            raise ValueError(f"Unknown optimizer type: {optimizer_type}")

    def set_model_parameters(self, state_dict: Dict):
        """
        Set model parameters from global model

        Args:
            state_dict: State dictionary from global model
        """
        self.model.load_state_dict(state_dict)

        # Save global model for FedProx
        if self.proximal_mu > 0:
            self.global_model = copy.deepcopy(self.model)

    def get_model_parameters(self) -> Dict:
        """
        Get current model parameters

        Returns:
            State dictionary of the model
        """
        return self.model.state_dict()

    def train(self, epochs: int = 1) -> Tuple[Dict, float, int]:
        """
        Train the model locally

        Args:
            epochs: Number of local epochs

        Returns:
            Tuple of (model_state_dict, average_loss, num_samples)
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for epoch in range(epochs):
            epoch_loss = 0.0

            for batch_idx, (features, targets) in enumerate(self.dataloader):
                # Move to device
                features = features.to(self.device)
                targets = targets.to(self.device)

                # Zero gradients
                self.optimizer.zero_grad()

                # Forward pass
                outputs = self.model(features)

                # Calculate loss
                loss = self.criterion(outputs, targets)

                # Add proximal term for FedProx
                if self.proximal_mu > 0 and self.global_model is not None:
                    proximal_term = 0.0
                    for local_param, global_param in zip(
                        self.model.parameters(),
                        self.global_model.parameters()
                    ):
                        proximal_term += torch.sum((local_param - global_param) ** 2)

                    loss += (self.proximal_mu / 2) * proximal_term

                # Backward pass
                loss.backward()

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                # Update parameters
                self.optimizer.step()

                # Track loss
                epoch_loss += loss.item()
                num_batches += 1

            # Average loss for this epoch
            avg_epoch_loss = epoch_loss / len(self.dataloader)
            self.train_loss_history.append(avg_epoch_loss)
            total_loss += epoch_loss

            self.logger.debug(
                f"Client {self.client_id} - Epoch {epoch + 1}/{epochs} - "
                f"Loss: {avg_epoch_loss:.4f}"
            )

        # Calculate average loss across all epochs
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0

        return self.get_model_parameters(), avg_loss, self.num_samples

    def evaluate(self, dataloader: Optional[DataLoader] = None) -> Dict[str, float]:
        """
        Evaluate the model

        Args:
            dataloader: DataLoader to evaluate on (uses self.dataloader if None)

        Returns:
            Dictionary with evaluation metrics
        """
        if dataloader is None:
            dataloader = self.dataloader

        self.model.eval()

        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for features, targets in dataloader:
                features = features.to(self.device)
                targets = targets.to(self.device)

                # Forward pass
                outputs = self.model(features)

                # Calculate loss
                loss = self.criterion(outputs, targets)

                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0

        return {
            'loss': avg_loss,
            'num_samples': len(dataloader.dataset)
        }

    def get_gradients(self) -> Dict[str, torch.Tensor]:
        """
        Get current gradients

        Returns:
            Dictionary mapping parameter names to gradients
        """
        gradients = {}

        for name, param in self.model.named_parameters():
            if param.grad is not None:
                gradients[name] = param.grad.clone()

        return gradients

    def update_learning_rate(self, new_lr: float):
        """
        Update learning rate

        Args:
            new_lr: New learning rate
        """
        self.learning_rate = new_lr

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = new_lr

        self.logger.info(f"Client {self.client_id} - Updated learning rate to {new_lr}")

    def get_num_samples(self) -> int:
        """Get number of samples for this client"""
        return self.num_samples

    def reset_optimizer(self):
        """Reset optimizer state"""
        optimizer_type = self.optimizer.__class__.__name__.lower()
        self.optimizer = self._get_optimizer(optimizer_type)

    def __repr__(self) -> str:
        return f"FederatedClient(id={self.client_id}, samples={self.num_samples})"
