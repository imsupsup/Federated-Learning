"""Federated Learning components"""

from .client import FederatedClient
from .server import FederatedServer
from .aggregation import FedAvg, FedProx

__all__ = ['FederatedClient', 'FederatedServer', 'FedAvg', 'FedProx']
