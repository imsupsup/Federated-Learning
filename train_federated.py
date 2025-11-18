"""
Main training script for Federated Learning
"""

import os
import sys
import argparse
import random
import numpy as np
import torch
from pathlib import Path
from typing import List

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.models import LSTMLoadForecaster
from src.data import DataPreprocessor, LoadForecastDataset
from src.federated import FederatedClient, FederatedServer
from src.utils import Config, get_experiment_logger, calculate_metrics, MetricsTracker


def set_seed(seed: int):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_household_data(config: Config, logger):
    """
    Load and preprocess household data

    Args:
        config: Configuration object
        logger: Logger

    Returns:
        Dictionary of {household_id: (train_dataset, val_dataset, test_dataset)}
    """
    data_dir = Path(config.get('data.data_dir'))

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    # Get all CSV files
    csv_files = list(data_dir.glob("*.csv"))

    if len(csv_files) == 0:
        raise ValueError(f"No CSV files found in {data_dir}")

    logger.info(f"Found {len(csv_files)} household data files")

    # Initialize preprocessor
    preprocessor = DataPreprocessor(scaler_type=config.get('data.scaler_type'))

    household_datasets = {}

    for csv_file in csv_files:
        try:
            # Load data
            df = preprocessor.load_household_data(str(csv_file))

            # Add time features
            df = preprocessor.add_time_features(df)

            # Handle missing values
            df = preprocessor.handle_missing_values(df)

            # Get feature columns
            feature_cols = config.get('data.feature_columns')

            # Filter to only available columns
            available_feature_cols = [col for col in feature_cols if col in df.columns]

            if len(available_feature_cols) == 0:
                logger.warning(f"No feature columns found in {csv_file.name}, skipping")
                continue

            # Check if target column exists
            target_col = config.get('data.target_column')
            if target_col not in df.columns:
                logger.warning(f"Target column '{target_col}' not found in {csv_file.name}, skipping")
                continue

            # Split data
            train_df, val_df, test_df = preprocessor.split_train_val_test(
                df,
                train_ratio=config.get('data.train_ratio'),
                val_ratio=config.get('data.val_ratio'),
                test_ratio=config.get('data.test_ratio')
            )

            # Check if we have enough data
            min_samples = config.get('data.seq_length') + config.get('data.forecast_horizon')
            if len(train_df) < min_samples:
                logger.warning(f"Insufficient training data in {csv_file.name}, skipping")
                continue

            # Prepare features and targets
            train_features = preprocessor.prepare_features(train_df, available_feature_cols)
            train_targets = preprocessor.prepare_target(train_df, target_col)

            val_features = preprocessor.prepare_features(val_df, available_feature_cols)
            val_targets = preprocessor.prepare_target(val_df, target_col)

            test_features = preprocessor.prepare_features(test_df, available_feature_cols)
            test_targets = preprocessor.prepare_target(test_df, target_col)

            # Create datasets
            train_dataset = LoadForecastDataset(
                train_features,
                train_targets,
                seq_length=config.get('data.seq_length'),
                forecast_horizon=config.get('data.forecast_horizon')
            )

            val_dataset = LoadForecastDataset(
                val_features,
                val_targets,
                seq_length=config.get('data.seq_length'),
                forecast_horizon=config.get('data.forecast_horizon')
            )

            test_dataset = LoadForecastDataset(
                test_features,
                test_targets,
                seq_length=config.get('data.seq_length'),
                forecast_horizon=config.get('data.forecast_horizon')
            )

            household_id = csv_file.stem  # Use filename without extension as ID
            household_datasets[household_id] = (train_dataset, val_dataset, test_dataset)

            logger.info(
                f"Loaded {household_id}: "
                f"train={len(train_dataset)}, "
                f"val={len(val_dataset)}, "
                f"test={len(test_dataset)}"
            )

        except Exception as e:
            logger.error(f"Error loading {csv_file.name}: {str(e)}")
            continue

    if len(household_datasets) == 0:
        raise ValueError("No valid household datasets loaded")

    logger.info(f"Successfully loaded {len(household_datasets)} households")

    return household_datasets


def create_clients(household_datasets: dict, model_template, config: Config, device, logger) -> List[FederatedClient]:
    """
    Create federated clients for each household

    Args:
        household_datasets: Dictionary of household datasets
        model_template: Model to copy for each client
        config: Configuration
        device: Device to use
        logger: Logger

    Returns:
        List of FederatedClient instances
    """
    from torch.utils.data import DataLoader

    clients = []

    for household_id, (train_dataset, _, _) in household_datasets.items():
        # Create dataloader
        dataloader = DataLoader(
            train_dataset,
            batch_size=config.get('data.batch_size'),
            shuffle=True,
            drop_last=False
        )

        # Create client model (copy of global model)
        import copy
        client_model = copy.deepcopy(model_template)

        # Create client
        client = FederatedClient(
            client_id=household_id,
            model=client_model,
            dataloader=dataloader,
            device=device,
            learning_rate=config.get('training.learning_rate'),
            optimizer_type=config.get('training.optimizer'),
            proximal_mu=config.get('federated.proximal_mu', 0.0)
        )

        clients.append(client)

    logger.info(f"Created {len(clients)} federated clients")

    return clients


def create_validation_dataloader(household_datasets: dict, config: Config):
    """Create combined validation dataloader"""
    from torch.utils.data import DataLoader, ConcatDataset

    val_datasets = [val_ds for _, val_ds, _ in household_datasets.values()]
    combined_val_dataset = ConcatDataset(val_datasets)

    val_dataloader = DataLoader(
        combined_val_dataset,
        batch_size=config.get('data.batch_size'),
        shuffle=False
    )

    return val_dataloader


def train(config: Config, logger):
    """
    Main training function

    Args:
        config: Configuration object
        logger: Logger
    """
    # Set device
    if config.get('device.use_cuda') and torch.cuda.is_available():
        device = torch.device(f"cuda:{config.get('device.cuda_device')}")
    else:
        device = torch.device('cpu')

    logger.info(f"Using device: {device}")

    # Load data
    logger.info("Loading household data...")
    household_datasets = load_household_data(config, logger)

    # Get input size from first dataset
    first_dataset = list(household_datasets.values())[0][0]
    input_size = first_dataset.get_feature_dim()
    logger.info(f"Input feature dimension: {input_size}")

    # Update config with actual input size
    config.set('model.input_size', input_size)

    # Create global model
    logger.info("Creating global model...")

    model_name = config.get('model.name', 'LSTM')
    if model_name == 'BiLSTM':
        from src.models.lstm_model import BiLSTMLoadForecaster
        global_model = BiLSTMLoadForecaster(
            input_size=input_size,
            hidden_size=config.get('model.hidden_size'),
            num_layers=config.get('model.num_layers'),
            output_size=config.get('model.output_size'),
            dropout=config.get('model.dropout')
        )
    else:
        global_model = LSTMLoadForecaster(
            input_size=input_size,
            hidden_size=config.get('model.hidden_size'),
            num_layers=config.get('model.num_layers'),
            output_size=config.get('model.output_size'),
            dropout=config.get('model.dropout')
        )

    global_model.init_weights()
    logger.info(f"Model: {global_model.__class__.__name__}")
    logger.info(f"Total parameters: {sum(p.numel() for p in global_model.parameters()):,}")

    # Create federated server
    logger.info("Creating federated server...")

    aggregation_kwargs = {
        'weighted': True
    }

    if config.get('federated.aggregation_strategy') == 'fedprox':
        aggregation_kwargs['mu'] = config.get('federated.proximal_mu')
    elif config.get('federated.aggregation_strategy') == 'fedadam':
        aggregation_kwargs['learning_rate'] = config.get('federated.server_lr')
        aggregation_kwargs['beta1'] = config.get('federated.beta1')
        aggregation_kwargs['beta2'] = config.get('federated.beta2')

    server = FederatedServer(
        global_model=global_model,
        device=device,
        aggregation_strategy=config.get('federated.aggregation_strategy'),
        aggregation_kwargs=aggregation_kwargs
    )

    # Create clients
    logger.info("Creating federated clients...")
    clients = create_clients(household_datasets, global_model, config, device, logger)

    # Create validation dataloader
    val_dataloader = create_validation_dataloader(household_datasets, config)

    # Create metrics tracker
    metrics_tracker = MetricsTracker()

    # Create save directory
    save_dir = Path(config.get('logging.save_dir'))
    save_dir.mkdir(parents=True, exist_ok=True)

    # Training loop
    logger.info("Starting federated training...")
    logger.info(f"Total rounds: {config.get('federated.num_rounds')}")
    logger.info(f"Clients per round: {int(len(clients) * config.get('federated.client_fraction'))}")
    logger.info(f"Local epochs: {config.get('federated.local_epochs')}")

    best_val_loss = float('inf')
    patience_counter = 0

    for round_num in range(1, config.get('federated.num_rounds') + 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"Round {round_num}/{config.get('federated.num_rounds')}")
        logger.info(f"{'='*60}")

        # Train for one round
        train_stats = server.train_round(
            clients=clients,
            local_epochs=config.get('federated.local_epochs'),
            client_fraction=config.get('federated.client_fraction'),
            random_selection=config.get('federated.random_selection')
        )

        # Log training statistics
        logger.info(f"Training - Average Loss: {train_stats['avg_train_loss']:.4f}")

        # Evaluate on validation set
        if round_num % config.get('logging.print_interval') == 0:
            val_metrics = server.evaluate(val_dataloader)

            logger.info(f"Validation Metrics:")
            logger.info(f"  Loss: {val_metrics['loss']:.4f}")
            logger.info(f"  RMSE: {val_metrics['rmse']:.4f}")
            logger.info(f"  MAE: {val_metrics['mae']:.4f}")
            logger.info(f"  MAPE: {val_metrics['mape']:.2f}%")

            # Track metrics
            metrics_tracker.update(val_metrics, round_num)

            # Early stopping
            if val_metrics['loss'] < best_val_loss - config.get('training.min_delta'):
                best_val_loss = val_metrics['loss']
                patience_counter = 0

                # Save best model
                best_model_path = save_dir / "best_model.pt"
                server.save_model(str(best_model_path))
                logger.info(f"Saved best model (loss: {best_val_loss:.4f})")

            else:
                patience_counter += 1
                logger.info(f"No improvement. Patience: {patience_counter}/{config.get('training.early_stopping_patience')}")

                if patience_counter >= config.get('training.early_stopping_patience'):
                    logger.info("Early stopping triggered!")
                    break

        # Save checkpoint
        if round_num % config.get('logging.save_interval') == 0:
            checkpoint_path = save_dir / f"checkpoint_round_{round_num}.pt"
            server.save_model(str(checkpoint_path))
            logger.info(f"Saved checkpoint at round {round_num}")

    # Save final model
    final_model_path = save_dir / "final_model.pt"
    server.save_model(str(final_model_path))
    logger.info(f"Saved final model")

    # Print final summary
    logger.info("\n" + "="*60)
    logger.info("Training Complete!")
    logger.info("="*60)
    logger.info(f"Best validation loss: {best_val_loss:.4f}")
    logger.info(f"Final model saved to: {final_model_path}")

    return server, metrics_tracker


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Federated Learning for Load Forecasting")
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Random seed (overrides config)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (cpu or cuda)'
    )

    args = parser.parse_args()

    # Load configuration
    config = Config(args.config)
    config.print_config()

    # Override config with command line arguments
    if args.seed is not None:
        config.set('experiment.seed', args.seed)

    if args.device is not None:
        if args.device == 'cpu':
            config.set('device.use_cuda', False)
        else:
            config.set('device.use_cuda', True)

    # Set random seed
    seed = config.get('experiment.seed')
    set_seed(seed)

    # Setup logger
    logger = get_experiment_logger(
        experiment_name=config.get('experiment.name'),
        log_dir=config.get('logging.log_dir')
    )

    logger.info(f"Experiment: {config.get('experiment.name')}")
    logger.info(f"Description: {config.get('experiment.description')}")
    logger.info(f"Random seed: {seed}")

    try:
        # Train
        server, metrics_tracker = train(config, logger)

        logger.info("Experiment completed successfully!")

    except Exception as e:
        logger.error(f"Error during training: {str(e)}", exc_info=True)
        raise


if __name__ == '__main__':
    main()
