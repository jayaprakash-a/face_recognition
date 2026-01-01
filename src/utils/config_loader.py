"""
Configuration loader module for the face recognition network.

This module provides utilities to load and validate YAML configuration files.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml


class ConfigurationError(Exception):
    """Custom exception for configuration-related errors."""
    pass


class Config:
    """
    Configuration class to load and manage application settings.
    
    This class loads configuration from a YAML file and provides
    dot-notation access to nested configuration values.
    
    Example:
        >>> config = Config("configs/config.yaml")
        >>> batch_size = config.get("training.batch_size")
        >>> learning_rate = config.get("training.learning_rate", default=0.001)
    """
    
    def __init__(self, config_path: str):
        """
        Initialize the configuration loader.
        
        Args:
            config_path: Path to the YAML configuration file.
            
        Raises:
            ConfigurationError: If the config file doesn't exist or is invalid.
        """
        self.config_path = Path(config_path)
        self._config = self._load_config()
        self._validate_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """
        Load configuration from YAML file.
        
        Returns:
            Dictionary containing the configuration.
            
        Raises:
            ConfigurationError: If file doesn't exist or YAML is invalid.
        """
        if not self.config_path.exists():
            raise ConfigurationError(
                f"Configuration file not found: {self.config_path}"
            )
        
        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
                
            if config is None:
                raise ConfigurationError(
                    f"Configuration file is empty: {self.config_path}"
                )
                
            return config
            
        except yaml.YAMLError as e:
            raise ConfigurationError(
                f"Invalid YAML in configuration file: {e}"
            )
        except Exception as e:
            raise ConfigurationError(
                f"Error reading configuration file: {e}"
            )
    
    def _validate_config(self) -> None:
        """
        Validate that required configuration keys exist.
        
        Raises:
            ConfigurationError: If required keys are missing.
        """
        required_keys = [
            "training",
            "model",
            "data",
        ]
        
        for key in required_keys:
            if key not in self._config:
                raise ConfigurationError(
                    f"Required configuration section missing: {key}"
                )
        
        # Validate nested required keys
        if "batch_size" not in self._config["training"]:
            raise ConfigurationError(
                "Required key 'training.batch_size' is missing"
            )
        
        if "learning_rate" not in self._config["training"]:
            raise ConfigurationError(
                "Required key 'training.learning_rate' is missing"
            )
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get a configuration value using dot notation.
        
        Args:
            key_path: Dot-separated path to the configuration key.
                     Example: "training.batch_size"
            default: Default value to return if key doesn't exist.
            
        Returns:
            The configuration value or default if not found.
            
        Example:
            >>> config.get("training.batch_size")
            32
            >>> config.get("missing.key", default=10)
            10
        """
        keys = key_path.split('.')
        value = self._config
        
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            if default is not None:
                return default
            raise ConfigurationError(
                f"Configuration key not found: {key_path}"
            )
    
    def set(self, key_path: str, value: Any) -> None:
        """
        Set a configuration value using dot notation.
        
        Args:
            key_path: Dot-separated path to the configuration key.
            value: Value to set.
            
        Example:
            >>> config.set("training.batch_size", 64)
        """
        keys = key_path.split('.')
        config = self._config
        
        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
        
        config[keys[-1]] = value
    
    def get_section(self, section: str) -> Dict[str, Any]:
        """
        Get an entire configuration section.
        
        Args:
            section: Name of the configuration section.
            
        Returns:
            Dictionary containing the section configuration.
            
        Raises:
            ConfigurationError: If section doesn't exist.
        """
        if section not in self._config:
            raise ConfigurationError(
                f"Configuration section not found: {section}"
            )
        return self._config[section]
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Get the entire configuration as a dictionary.
        
        Returns:
            Dictionary containing all configuration.
        """
        return self._config.copy()
    
    def save(self, output_path: Optional[str] = None) -> None:
        """
        Save the current configuration to a YAML file.
        
        Args:
            output_path: Path to save the config. If None, overwrites original.
        """
        save_path = output_path or self.config_path
        
        try:
            with open(save_path, 'w') as f:
                yaml.safe_dump(self._config, f, default_flow_style=False)
        except Exception as e:
            raise ConfigurationError(
                f"Error saving configuration to {save_path}: {e}"
            )
    
    def __repr__(self) -> str:
        """String representation of the configuration."""
        return f"Config(path={self.config_path}, sections={list(self._config.keys())})"


def load_config(config_path: str = "configs/config.yaml") -> Config:
    """
    Convenience function to load a configuration file.
    
    Args:
        config_path: Path to the YAML configuration file.
        
    Returns:
        Config object with loaded configuration.
        
    Example:
        >>> config = load_config("configs/config.yaml")
        >>> batch_size = config.get("training.batch_size")
    """
    return Config(config_path)


def merge_configs(base_config: Dict[str, Any], 
                  override_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge two configuration dictionaries, with override_config taking precedence.
    
    Args:
        base_config: Base configuration dictionary.
        override_config: Configuration values to override.
        
    Returns:
        Merged configuration dictionary.
    """
    merged = base_config.copy()
    
    for key, value in override_config.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value
    
    return merged
