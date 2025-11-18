"""
Evaluation script for trained Federated Learning model
"""

import os
import sys
import argparse
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, ConcatDataset

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.models import LSTMLoadForecaster
from src.data import DataPreprocessor, LoadForecastDataset
from src.utils import Config, setup_logger, calculate_metrics, print_metrics


def load_test_data(config: Config, logger):
    """
    Load test datasets for all households

    Args:
        config: Configuration
        logger: Logger

    Returns:
        Dictionary of test datasets and combined test dataloader
    """
    data_dir = Path(config.get('data.data_dir'))
    csv_files = list(data_dir.glob("*.csv"))

    logger.info(f"Found {len(csv_files)} household data files")

    preprocessor = DataPreprocessor(scaler_type=config.get('data.scaler_type'))

    test_datasets = {}

    for csv_file in csv_files:
        try:
            df = preprocessor.load_household_data(str(csv_file))
            df = preprocessor.add_time_features(df)
            df = preprocessor.handle_missing_values(df)

            feature_cols = config.get('data.feature_columns')
            available_feature_cols = [col for col in feature_cols if col in df.columns]
            target_col = config.get('data.target_column')

            if len(available_feature_cols) == 0 or target_col not in df.columns:
                continue

            # Split data
            _, _, test_df = preprocessor.split_train_val_test(
                df,
                train_ratio=config.get('data.train_ratio'),
                val_ratio=config.get('data.val_ratio'),
                test_ratio=config.get('data.test_ratio')
            )

            # Prepare test data
            test_features = preprocessor.prepare_features(test_df, available_feature_cols)
            test_targets = preprocessor.prepare_target(test_df, target_col)

            test_dataset = LoadForecastDataset(
                test_features,
                test_targets,
                seq_length=config.get('data.seq_length'),
                forecast_horizon=config.get('data.forecast_horizon')
            )

            household_id = csv_file.stem
            test_datasets[household_id] = (test_dataset, preprocessor)

            logger.info(f"Loaded {household_id}: test={len(test_dataset)}")

        except Exception as e:
            logger.error(f"Error loading {csv_file.name}: {str(e)}")
            continue

    # Create combined test dataloader
    all_test_datasets = [ds for ds, _ in test_datasets.values()]
    combined_test_dataset = ConcatDataset(all_test_datasets)

    test_dataloader = DataLoader(
        combined_test_dataset,
        batch_size=config.get('data.batch_size'),
        shuffle=False
    )

    return test_datasets, test_dataloader


def evaluate_model(model, dataloader, device, logger):
    """
    Evaluate model on dataloader

    Args:
        model: Trained model
        dataloader: Test dataloader
        device: Device to use
        logger: Logger

    Returns:
        Dictionary with metrics and predictions
    """
    model.eval()
    criterion = torch.nn.MSELoss()

    all_predictions = []
    all_targets = []
    total_loss = 0.0

    with torch.no_grad():
        for features, targets in dataloader:
            features = features.to(device)
            targets = targets.to(device)

            # Forward pass
            outputs = model(features)

            # Calculate loss
            loss = criterion(outputs, targets)
            total_loss += loss.item()

            # Store predictions and targets
            all_predictions.append(outputs.cpu())
            all_targets.append(targets.cpu())

    # Concatenate all batches
    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    # Calculate metrics
    metrics = calculate_metrics(all_predictions, all_targets)
    metrics['loss'] = total_loss / len(dataloader)

    return metrics, all_predictions, all_targets


def evaluate_per_household(model, test_datasets, device, logger):
    """
    Evaluate model per household

    Args:
        model: Trained model
        test_datasets: Dictionary of test datasets
        device: Device
        logger: Logger

    Returns:
        Dictionary of per-household metrics
    """
    per_household_metrics = {}

    for household_id, (test_dataset, preprocessor) in test_datasets.items():
        dataloader = DataLoader(
            test_dataset,
            batch_size=32,
            shuffle=False
        )

        metrics, predictions, targets = evaluate_model(
            model, dataloader, device, logger
        )

        per_household_metrics[household_id] = metrics

        logger.info(f"\n{household_id}:")
        logger.info(f"  RMSE: {metrics['rmse']:.4f}")
        logger.info(f"  MAE: {metrics['mae']:.4f}")
        logger.info(f"  MAPE: {metrics['mape']:.2f}%")

    return per_household_metrics


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Evaluate Federated Learning Model")
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='checkpoints/best_model.pt',
        help='Path to trained model checkpoint'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (cpu or cuda)'
    )
    parser.add_argument(
        '--per-household',
        action='store_true',
        help='Evaluate per household'
    )

    args = parser.parse_args()

    # Load configuration
    config = Config(args.config)

    # Setup logger
    logger = setup_logger("Evaluation")

    # Set device
    if args.device is not None:
        device = torch.device(args.device)
    elif config.get('device.use_cuda') and torch.cuda.is_available():
        device = torch.device(f"cuda:{config.get('device.cuda_device')}")
    else:
        device = torch.device('cpu')

    logger.info(f"Using device: {device}")

    # Load test data
    logger.info("Loading test data...")
    test_datasets, test_dataloader = load_test_data(config, logger)

    # Get input size
    first_dataset = list(test_datasets.values())[0][0]
    input_size = first_dataset.get_feature_dim()

    # Create model
    logger.info("Creating model...")

    model_name = config.get('model.name', 'LSTM')
    if model_name == 'BiLSTM':
        from src.models.lstm_model import BiLSTMLoadForecaster
        model = BiLSTMLoadForecaster(
            input_size=input_size,
            hidden_size=config.get('model.hidden_size'),
            num_layers=config.get('model.num_layers'),
            output_size=config.get('model.output_size'),
            dropout=config.get('model.dropout')
        )
    else:
        model = LSTMLoadForecaster(
            input_size=input_size,
            hidden_size=config.get('model.hidden_size'),
            num_layers=config.get('model.num_layers'),
            output_size=config.get('model.output_size'),
            dropout=config.get('model.dropout')
        )

    # Load checkpoint
    logger.info(f"Loading model from {args.model}...")

    if not Path(args.model).exists():
        logger.error(f"Model file not found: {args.model}")
        return

    checkpoint = torch.load(args.model, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    logger.info("Model loaded successfully!")

    # Evaluate on combined test set
    logger.info("\n" + "="*60)
    logger.info("Overall Test Set Evaluation")
    logger.info("="*60)

    metrics, predictions, targets = evaluate_model(
        model, test_dataloader, device, logger
    )

    print_metrics(metrics, prefix="Test Set Metrics")

    # Per-household evaluation
    if args.per_household:
        logger.info("\n" + "="*60)
        logger.info("Per-Household Evaluation")
        logger.info("="*60)

        per_household_metrics = evaluate_per_household(
            model, test_datasets, device, logger
        )

        # Calculate average metrics across households
        avg_metrics = {}
        for metric_name in ['rmse', 'mae', 'mape']:
            values = [m[metric_name] for m in per_household_metrics.values()]
            avg_metrics[metric_name] = np.mean(values)

        logger.info("\n" + "="*60)
        logger.info("Average Per-Household Metrics")
        logger.info("="*60)
        print_metrics(avg_metrics)

    logger.info("\nEvaluation complete!")


if __name__ == '__main__':
    main()
