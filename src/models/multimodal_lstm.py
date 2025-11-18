"""
Multi-modal LSTM model for device-based forecasting
Handles multiple input modalities (weather, generation history, etc.)
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional


class ModalityEncoder(nn.Module):
    """단일 Modality를 위한 LSTM Encoder"""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.2
    ):
        super(ModalityEncoder, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_length, input_size)

        Returns:
            Last hidden state: (batch_size, hidden_size)
        """
        lstm_out, (h_n, c_n) = self.lstm(x)
        # Use the last hidden state
        return h_n[-1]  # (batch_size, hidden_size)


class MultiModalLSTMForecaster(nn.Module):
    """
    Multi-modal LSTM 예측 모델

    여러 modality의 입력을 각각 인코딩한 후 결합하여 예측
    """

    def __init__(
        self,
        modality_configs: Dict[str, int],
        hidden_size: int = 64,
        num_layers: int = 2,
        output_size: int = 24,
        dropout: float = 0.2,
        fusion_method: str = 'concat'
    ):
        """
        Args:
            modality_configs: {modality_name: input_feature_dim}
            hidden_size: LSTM hidden size
            num_layers: Number of LSTM layers
            output_size: Output forecast horizon
            dropout: Dropout probability
            fusion_method: How to fuse modalities ('concat', 'mean', 'attention')
        """
        super(MultiModalLSTMForecaster, self).__init__()

        self.modality_names = list(modality_configs.keys())
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.fusion_method = fusion_method

        # Create encoder for each modality
        self.encoders = nn.ModuleDict()
        for modality, input_dim in modality_configs.items():
            self.encoders[modality] = ModalityEncoder(
                input_size=input_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout
            )

        # Fusion layer
        if fusion_method == 'concat':
            fusion_dim = hidden_size * len(modality_configs)
        elif fusion_method == 'mean':
            fusion_dim = hidden_size
        elif fusion_method == 'attention':
            fusion_dim = hidden_size
            self.attention = nn.MultiheadAttention(
                embed_dim=hidden_size,
                num_heads=4,
                dropout=dropout
            )
        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}")

        # Prediction head
        self.fc1 = nn.Linear(fusion_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc3 = nn.Linear(hidden_size // 2, output_size)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass

        Args:
            x_dict: {modality_name: tensor of shape (batch_size, seq_length, feature_dim)}

        Returns:
            Predictions of shape (batch_size, output_size)
        """
        # Encode each modality
        encoded_features = []

        for modality in self.modality_names:
            if modality in x_dict:
                encoded = self.encoders[modality](x_dict[modality])
                encoded_features.append(encoded)

        if len(encoded_features) == 0:
            raise ValueError("No valid modality found in input")

        # Fuse modalities
        if self.fusion_method == 'concat':
            # Concatenate all encoded features
            fused = torch.cat(encoded_features, dim=1)

        elif self.fusion_method == 'mean':
            # Average all encoded features
            stacked = torch.stack(encoded_features, dim=0)
            fused = torch.mean(stacked, dim=0)

        elif self.fusion_method == 'attention':
            # Attention-based fusion
            # Stack: (num_modalities, batch_size, hidden_size)
            stacked = torch.stack(encoded_features, dim=0)

            # Attention expects (seq_len, batch, embed_dim)
            attn_out, _ = self.attention(stacked, stacked, stacked)

            # Take mean across modalities
            fused = torch.mean(attn_out, dim=0)

        # Prediction head
        out = self.relu(self.fc1(fused))
        out = self.dropout(out)
        out = self.relu(self.fc2(out))
        out = self.dropout(out)
        out = self.fc3(out)

        return out

    def init_weights(self):
        """Initialize weights using Xavier initialization"""
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() > 1:
                nn.init.xavier_normal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)


class SimpleMultiModalLSTM(nn.Module):
    """
    간단한 Multi-modal LSTM (concat only)
    """

    def __init__(
        self,
        modality_input_sizes: Dict[str, int],
        hidden_size: int = 64,
        num_layers: int = 2,
        output_size: int = 24,
        dropout: float = 0.2
    ):
        super(SimpleMultiModalLSTM, self).__init__()

        # Concatenate all inputs
        total_input_size = sum(modality_input_sizes.values())

        self.lstm = nn.LSTM(
            input_size=total_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc2 = nn.Linear(hidden_size // 2, output_size)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            x_dict: {modality: (batch, seq, features)}

        Returns:
            Predictions (batch, output_size)
        """
        # Concatenate all modalities along feature dimension
        x_list = [x for x in x_dict.values()]

        if len(x_list) == 0:
            raise ValueError("No input modality")

        # Concatenate: (batch, seq, total_features)
        x_concat = torch.cat(x_list, dim=-1)

        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(x_concat)

        # Use last hidden state
        last_hidden = h_n[-1]

        # Prediction
        out = self.relu(self.fc1(last_hidden))
        out = self.dropout(out)
        out = self.fc2(out)

        return out

    def init_weights(self):
        """Initialize weights"""
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() > 1:
                nn.init.xavier_normal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
