"""
Configuration management
"""

import yaml
from pathlib import Path
from typing import Dict, Any


class Config:
    """
    Configuration class to manage experiment settings
    """

    def __init__(self, config_path: str):
        """
        Args:
            config_path: Path to YAML configuration file
        """
        self.config_path = Path(config_path)
        self.config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)

        return config

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value

        Args:
            key: Key in dot notation (e.g., 'model.hidden_size')
            default: Default value if key not found

        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default

        return value

    def set(self, key: str, value: Any):
        """
        Set configuration value

        Args:
            key: Key in dot notation
            value: Value to set
        """
        keys = key.split('.')
        config = self.config

        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        config[keys[-1]] = value

    def save(self, path: str = None):
        """
        Save configuration to file

        Args:
            path: Path to save (uses original path if None)
        """
        if path is None:
            path = self.config_path

        with open(path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)

    def update(self, updates: Dict[str, Any]):
        """
        Update configuration with dictionary

        Args:
            updates: Dictionary of updates
        """
        for key, value in updates.items():
            self.set(key, value)

    def to_dict(self) -> Dict[str, Any]:
        """Get configuration as dictionary"""
        return self.config

    def __getitem__(self, key: str):
        """Allow dict-like access"""
        return self.get(key)

    def __setitem__(self, key: str, value: Any):
        """Allow dict-like assignment"""
        self.set(key, value)

    def __repr__(self) -> str:
        return f"Config(path={self.config_path})"

    def print_config(self):
        """Print configuration in readable format"""
        print("\n" + "=" * 50)
        print("Configuration")
        print("=" * 50)
        self._print_dict(self.config)
        print("=" * 50 + "\n")

    def _print_dict(self, d: dict, indent: int = 0):
        """Recursively print dictionary"""
        for key, value in d.items():
            if isinstance(value, dict):
                print("  " * indent + f"{key}:")
                self._print_dict(value, indent + 1)
            else:
                print("  " * indent + f"{key}: {value}")
