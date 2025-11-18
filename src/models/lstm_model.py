"""
LSTM Model for Load Forecasting
"""

import torch
import torch.nn as nn


class LSTMLoadForecaster(nn.Module):
    """
    LSTM-based model for electricity load forecasting

    Args:
        input_size: Number of input features
        hidden_size: Number of LSTM hidden units
        num_layers: Number of LSTM layers
        output_size: Number of forecast steps (default: 24 for 24-hour ahead)
        dropout: Dropout probability
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        output_size: int = 24,
        dropout: float = 0.2
    ):
        super(LSTMLoadForecaster, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Fully connected layers
        self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc2 = nn.Linear(hidden_size // 2, output_size)

        # Activation and regularization
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Forward pass

        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)

        Returns:
            Output tensor of shape (batch_size, output_size)
        """
        # LSTM forward pass
        # output shape: (batch_size, seq_length, hidden_size)
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Use the last hidden state
        # h_n shape: (num_layers, batch_size, hidden_size)
        last_hidden = h_n[-1]  # Shape: (batch_size, hidden_size)

        # Fully connected layers
        out = self.relu(self.fc1(last_hidden))
        out = self.dropout(out)
        out = self.fc2(out)

        return out

    def init_weights(self):
        """Initialize weights using Xavier initialization"""
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)


class BiLSTMLoadForecaster(nn.Module):
    """
    Bidirectional LSTM model for load forecasting
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        output_size: int = 24,
        dropout: float = 0.2
    ):
        super(BiLSTMLoadForecaster, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        # FC layers (input size * 2 because of bidirectional)
        self.fc1 = nn.Linear(hidden_size * 2, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """Forward pass"""
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Concatenate forward and backward hidden states
        # h_n shape: (num_layers * 2, batch_size, hidden_size)
        forward_hidden = h_n[-2]
        backward_hidden = h_n[-1]
        last_hidden = torch.cat([forward_hidden, backward_hidden], dim=1)

        out = self.relu(self.fc1(last_hidden))
        out = self.dropout(out)
        out = self.fc2(out)

        return out
