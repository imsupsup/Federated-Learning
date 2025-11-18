"""
Unit tests for models
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
from src.models import LSTMLoadForecaster
from src.models.lstm_model import BiLSTMLoadForecaster


def test_lstm_forward():
    """Test LSTM forward pass"""
    batch_size = 4
    seq_length = 168
    input_size = 10
    output_size = 24

    model = LSTMLoadForecaster(
        input_size=input_size,
        hidden_size=64,
        num_layers=2,
        output_size=output_size,
        dropout=0.2
    )

    # Create dummy input
    x = torch.randn(batch_size, seq_length, input_size)

    # Forward pass
    output = model(x)

    # Check output shape
    assert output.shape == (batch_size, output_size), \
        f"Expected shape {(batch_size, output_size)}, got {output.shape}"

    print("✓ LSTM forward pass test passed")


def test_bilstm_forward():
    """Test BiLSTM forward pass"""
    batch_size = 4
    seq_length = 168
    input_size = 10
    output_size = 24

    model = BiLSTMLoadForecaster(
        input_size=input_size,
        hidden_size=64,
        num_layers=2,
        output_size=output_size,
        dropout=0.2
    )

    # Create dummy input
    x = torch.randn(batch_size, seq_length, input_size)

    # Forward pass
    output = model(x)

    # Check output shape
    assert output.shape == (batch_size, output_size), \
        f"Expected shape {(batch_size, output_size)}, got {output.shape}"

    print("✓ BiLSTM forward pass test passed")


def test_model_parameters():
    """Test model parameters count"""
    model = LSTMLoadForecaster(
        input_size=10,
        hidden_size=64,
        num_layers=2,
        output_size=24
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    assert total_params > 0, "Model should have parameters"
    assert trainable_params == total_params, "All parameters should be trainable"

    print(f"✓ Model parameters test passed (total: {total_params:,})")


if __name__ == '__main__':
    print("Running model tests...\n")
    test_lstm_forward()
    test_bilstm_forward()
    test_model_parameters()
    print("\nAll model tests passed! ✓")
