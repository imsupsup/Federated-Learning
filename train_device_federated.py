"""
Device-based Federated Learning Training Script
각 풍력발전기(device)를 federated client로 학습
"""

import os
import sys
import argparse
import random
import numpy as np
import torch
import yaml
from pathlib import Path
from typing import List, Dict
from torch.utils.data import DataLoader

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.models import MultiModalLSTMForecaster, SimpleMultiModalLSTM
from src.data.multimodal import MultiDeviceDataManager
from src.federated import FederatedClient, FederatedServer
from src.utils import Config, get_experiment_logger, MetricsTracker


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


def load_device_config(config_path: str) -> List[Dict]:
    """Load device configurations"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config.get('devices', [])


def create_device_clients(
    data_manager: MultiDeviceDataManager,
    model_template,
    device: torch.device,
    config: Config,
    logger
) -> List[FederatedClient]:
    """Create federated clients for each device

    Args:
        data_manager: MultiDeviceDataManager
        model_template: Model to copy for each client
        device: torch device
        config: Configuration
        logger: Logger

    Returns:
        List of FederatedClient instances
    """
    clients = []

    for device_id in data_manager.get_all_device_ids():
        # Get device dataset
        full_dataset = data_manager.get_device_dataset(device_id)

        if full_dataset is None:
            logger.warning(f"No dataset for device {device_id}, skipping")
            continue

        # Split into train/val/test
        train_ds, val_ds, test_ds = data_manager.split_train_val_test(
            device_id=device_id,
            train_ratio=config.get('data.train_ratio', 0.7),
            val_ratio=config.get('data.val_ratio', 0.15),
            test_ratio=config.get('data.test_ratio', 0.15)
        )

        # Create dataloader for training
        train_dataloader = DataLoader(
            train_ds,
            batch_size=config.get('data.batch_size', 32),
            shuffle=True,
            drop_last=False,
            collate_fn=multimodal_collate_fn
        )

        # Create client model (copy of global model)
        import copy
        client_model = copy.deepcopy(model_template)

        # Create federated client
        client = FederatedClient(
            client_id=device_id,
            model=client_model,
            dataloader=train_dataloader,
            device=device,
            learning_rate=config.get('training.learning_rate', 0.001),
            optimizer_type=config.get('training.optimizer', 'adam'),
            proximal_mu=config.get('federated.proximal_mu', 0.0)
        )

        clients.append(client)

        logger.info(
            f"Created client for device {device_id}: "
            f"train_samples={len(train_ds)}"
        )

    logger.info(f"Created {len(clients)} federated clients")

    return clients


def multimodal_collate_fn(batch):
    """Custom collate function for multi-modal data

    Args:
        batch: List of (X_dict, y) tuples

    Returns:
        (batched_X_dict, batched_y)
    """
    # Separate X_dict and y
    X_dicts = [item[0] for item in batch]
    ys = [item[1] for item in batch]

    # Stack y
    batched_y = torch.stack(ys, dim=0)

    # Stack each modality
    batched_X_dict = {}

    # Get all modality names from first sample
    modality_names = list(X_dicts[0].keys())

    for modality in modality_names:
        modality_tensors = [x_dict[modality] for x_dict in X_dicts]
        batched_X_dict[modality] = torch.stack(modality_tensors, dim=0)

    return batched_X_dict, batched_y


def train(config: Config, logger):
    """Main training function

    Args:
        config: Configuration
        logger: Logger
    """
    # Set device
    if config.get('device.use_cuda') and torch.cuda.is_available():
        device = torch.device(f"cuda:{config.get('device.cuda_device')}")
    else:
        device = torch.device('cpu')

    logger.info(f"Using device: {device}")

    # Load device configurations
    device_configs = load_device_config(config.get('data.device_config'))
    logger.info(f"Loaded {len(device_configs)} device configurations")

    # Initialize data manager
    logger.info("Initializing MultiDeviceDataManager...")
    data_manager = MultiDeviceDataManager(
        data_dir=config.get('data.data_dir'),
        device_configs=device_configs,
        input_window=config.get('data.seq_length', 168),
        output_window=config.get('data.forecast_horizon', 24),
        device_type=config.get('data.device_type', 'WT')
    )

    # Load device data
    # Note: 실제 사용 시 데이터 파일 경로를 매핑해야 합니다
    # 여기서는 예시로 간단히 처리
    logger.info("Loading device data...")

    # Example data mapping (실제로는 config에서 읽어야 함)
    data_mapping = {}

    for dev_conf in device_configs:
        device_id = dev_conf['id']
        # 실제 경로로 변경 필요
        data_mapping[device_id] = {
            'weather': f"data/devices/{device_id}/weather.csv",
            'generation': f"data/devices/{device_id}/generation.csv",
            'capacity': dev_conf.get('capacity', 20000)
        }

    # Try to load devices
    loaded_count = data_manager.load_all_devices(data_mapping)

    if loaded_count == 0:
        logger.warning(
            "No devices loaded! Using dummy data for demonstration purposes."
        )
        # 데모용 더미 데이터 생성
        logger.info("Generating dummy data for 3 devices...")
        generate_dummy_device_data(data_manager, device_configs[:3], logger)

    # Get modality information from first device
    first_device_id = data_manager.get_all_device_ids()[0]
    first_device_info = data_manager.get_device_info(first_device_id)

    logger.info(f"Device info: {first_device_info}")

    # Create global model based on modality information
    modality_configs = first_device_info['feature_dims']

    logger.info(f"Creating global model with modalities: {modality_configs}")

    # Choose model type
    model_type = config.get('model.type', 'multimodal')

    if model_type == 'simple':
        global_model = SimpleMultiModalLSTM(
            modality_input_sizes=modality_configs,
            hidden_size=config.get('model.hidden_size', 64),
            num_layers=config.get('model.num_layers', 2),
            output_size=config.get('model.output_size', 24),
            dropout=config.get('model.dropout', 0.2)
        )
    else:
        global_model = MultiModalLSTMForecaster(
            modality_configs=modality_configs,
            hidden_size=config.get('model.hidden_size', 64),
            num_layers=config.get('model.num_layers', 2),
            output_size=config.get('model.output_size', 24),
            dropout=config.get('model.dropout', 0.2),
            fusion_method=config.get('model.fusion_method', 'concat')
        )

    global_model.init_weights()
    logger.info(f"Model: {global_model.__class__.__name__}")
    logger.info(f"Total parameters: {sum(p.numel() for p in global_model.parameters()):,}")

    # Create federated server
    logger.info("Creating federated server...")

    aggregation_kwargs = {'weighted': True}

    if config.get('federated.aggregation_strategy') == 'fedprox':
        aggregation_kwargs['mu'] = config.get('federated.proximal_mu')

    server = FederatedServer(
        global_model=global_model,
        device=device,
        aggregation_strategy=config.get('federated.aggregation_strategy', 'fedavg'),
        aggregation_kwargs=aggregation_kwargs
    )

    # Create clients
    logger.info("Creating federated clients...")
    clients = create_device_clients(data_manager, global_model, device, config, logger)

    if len(clients) == 0:
        logger.error("No clients created! Cannot proceed with training.")
        return None, None

    # Create metrics tracker
    metrics_tracker = MetricsTracker()

    # Create save directory
    save_dir = Path(config.get('logging.save_dir', 'checkpoints'))
    save_dir.mkdir(parents=True, exist_ok=True)

    # Training loop
    logger.info("Starting device-based federated training...")
    logger.info(f"Total rounds: {config.get('federated.num_rounds', 50)}")
    logger.info(f"Total devices: {len(clients)}")
    logger.info(f"Devices per round: {int(len(clients) * config.get('federated.client_fraction', 1.0))}")

    best_val_loss = float('inf')
    patience_counter = 0

    for round_num in range(1, config.get('federated.num_rounds', 50) + 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"Round {round_num}/{config.get('federated.num_rounds')}")
        logger.info(f"{'='*60}")

        # Train for one round
        train_stats = server.train_round(
            clients=clients,
            local_epochs=config.get('federated.local_epochs', 5),
            client_fraction=config.get('federated.client_fraction', 1.0),
            random_selection=config.get('federated.random_selection', False)
        )

        logger.info(f"Training - Average Loss: {train_stats['avg_train_loss']:.4f}")
        logger.info(f"Devices participated: {train_stats['num_clients']}")

        # Save checkpoint
        if round_num % config.get('logging.save_interval', 5) == 0:
            checkpoint_path = save_dir / f"device_fl_round_{round_num}.pt"
            server.save_model(str(checkpoint_path))
            logger.info(f"Saved checkpoint at round {round_num}")

        # Track best model
        if train_stats['avg_train_loss'] < best_val_loss:
            best_val_loss = train_stats['avg_train_loss']
            best_model_path = save_dir / "device_fl_best_model.pt"
            server.save_model(str(best_model_path))
            logger.info(f"Saved best model (loss: {best_val_loss:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1

        # Early stopping check
        if patience_counter >= config.get('training.early_stopping_patience', 10):
            logger.info("Early stopping triggered!")
            break

    # Save final model
    final_model_path = save_dir / "device_fl_final_model.pt"
    server.save_model(str(final_model_path))
    logger.info(f"Saved final model")

    # Print summary
    logger.info("\n" + "="*60)
    logger.info("Device-based Federated Training Complete!")
    logger.info("="*60)
    logger.info(f"Best training loss: {best_val_loss:.4f}")
    logger.info(f"Total devices: {len(clients)}")
    logger.info(f"Final model saved to: {final_model_path}")

    return server, metrics_tracker


def generate_dummy_device_data(
    data_manager: MultiDeviceDataManager,
    device_configs: List[Dict],
    logger
):
    """Generate dummy data for testing (when real data is not available)"""
    import pandas as pd

    for dev_conf in device_configs:
        device_id = dev_conf['id']
        capacity = dev_conf.get('capacity', 20000)

        logger.info(f"Generating dummy data for device {device_id}")

        # Create dummy time series (30 days, hourly)
        n_hours = 24 * 30
        dates = pd.date_range('2023-01-01', periods=n_hours, freq='H')

        # Dummy weather data
        weather_data = pd.DataFrame({
            'temperature': np.random.randn(n_hours) * 5 + 15,
            'wind_speed': np.random.rand(n_hours) * 15,
            'humidity': np.random.rand(n_hours) * 50 + 50
        }, index=dates)

        # Dummy generation data with daily pattern
        hour_of_day = dates.hour
        base_generation = np.sin(hour_of_day * np.pi / 12) ** 2  # Daily pattern
        noise = np.random.rand(n_hours) * 0.2
        power = (base_generation + noise) * capacity * 0.5

        generation_data = pd.DataFrame({
            'power': power
        }, index=dates)

        # Create modality data
        from src.data.multimodal.windowing import create_sequences_multimodal

        modality_data = {
            'weather': weather_data,
            'generation': generation_data
        }

        # Create sequences
        try:
            X_dict, y = create_sequences_multimodal(
                modality_data=modality_data,
                target_data=generation_data[['power']],
                input_window=data_manager.input_window,
                output_window=data_manager.output_window
            )

            # Create dataset
            from src.data.multimodal import DeviceDataset

            dataset = DeviceDataset(
                device_id=device_id,
                X_dict=X_dict,
                y=y
            )

            # Store in manager
            data_manager.device_datasets[device_id] = dataset
            data_manager.device_info[device_id] = {
                'modalities': dataset.get_modalities(),
                'feature_dims': dataset.get_feature_dims(),
                'num_samples': len(dataset)
            }

            logger.info(f"Created dummy dataset for {device_id}: {len(dataset)} samples")

        except Exception as e:
            logger.error(f"Failed to create dummy data for {device_id}: {e}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Device-based Federated Learning for Wind Power Forecasting"
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config/config_device_fl.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Random seed'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (cpu or cuda)'
    )

    args = parser.parse_args()

    # Load configuration
    if not Path(args.config).exists():
        print(f"Config file not found: {args.config}")
        print("Using default config/config.yaml")
        args.config = 'config/config.yaml'

    config = Config(args.config)
    config.print_config()

    # Override with command line arguments
    if args.seed is not None:
        config.set('experiment.seed', args.seed)

    if args.device is not None:
        if args.device == 'cpu':
            config.set('device.use_cuda', False)
        else:
            config.set('device.use_cuda', True)

    # Set seed
    seed = config.get('experiment.seed', 42)
    set_seed(seed)

    # Setup logger
    logger = get_experiment_logger(
        experiment_name="device_federated_learning",
        log_dir=config.get('logging.log_dir', 'logs')
    )

    logger.info("Device-based Federated Learning Experiment")
    logger.info(f"Random seed: {seed}")

    try:
        # Train
        server, metrics_tracker = train(config, logger)

        if server is not None:
            logger.info("Experiment completed successfully!")
        else:
            logger.error("Experiment failed!")

    except Exception as e:
        logger.error(f"Error during training: {str(e)}", exc_info=True)
        raise


if __name__ == '__main__':
    main()
