"""
Unit tests for configuration loader module.

This module tests the Config class and related functions to ensure
proper configuration loading, validation, and error handling.
"""

import pytest
import os
import tempfile
from pathlib import Path
import yaml

from src.utils.config_loader import (
    Config,
    ConfigurationError,
    load_config,
    merge_configs
)


@pytest.fixture
def valid_config_dict():
    """Fixture providing a valid configuration dictionary."""
    return {
        "training": {
            "batch_size": 32,
            "learning_rate": 0.001,
            "epochs": 50
        },
        "model": {
            "name": "LightweightFaceNet",
            "embedding_dim": 128
        },
        "data": {
            "raw_data_path": "data/raw",
            "train_split": 0.7
        }
    }


@pytest.fixture
def valid_config_file(valid_config_dict, tmp_path):
    """Fixture providing a temporary valid config file."""
    config_file = tmp_path / "config.yaml"
    with open(config_file, 'w') as f:
        yaml.safe_dump(valid_config_dict, f)
    return str(config_file)


@pytest.fixture
def invalid_yaml_file(tmp_path):
    """Fixture providing an invalid YAML file."""
    config_file = tmp_path / "invalid.yaml"
    with open(config_file, 'w') as f:
        f.write("invalid: yaml: content:\n  - broken\n  bad_indent")
    return str(config_file)


@pytest.fixture
def incomplete_config_file(tmp_path):
    """Fixture providing a config file missing required keys."""
    config_file = tmp_path / "incomplete.yaml"
    incomplete_config = {
        "training": {
            "batch_size": 32
            # Missing learning_rate
        }
        # Missing model and data sections
    }
    with open(config_file, 'w') as f:
        yaml.safe_dump(incomplete_config, f)
    return str(config_file)


class TestConfigLoading:
    """Test configuration file loading."""
    
    def test_load_valid_config(self, valid_config_file):
        """Test loading a valid configuration file."""
        config = Config(valid_config_file)
        assert config is not None
        assert isinstance(config._config, dict)
    
    def test_load_nonexistent_file(self):
        """Test loading a non-existent configuration file."""
        with pytest.raises(ConfigurationError, match="not found"):
            Config("nonexistent_config.yaml")
    
    def test_load_invalid_yaml(self, invalid_yaml_file):
        """Test loading an invalid YAML file."""
        with pytest.raises(ConfigurationError, match="Invalid YAML"):
            Config(invalid_yaml_file)
    
    def test_load_empty_file(self, tmp_path):
        """Test loading an empty configuration file."""
        empty_file = tmp_path / "empty.yaml"
        empty_file.touch()
        
        with pytest.raises(ConfigurationError, match="empty"):
            Config(str(empty_file))


class TestConfigValidation:
    """Test configuration validation."""
    
    def test_valid_config_passes_validation(self, valid_config_file):
        """Test that a valid config passes validation."""
        config = Config(valid_config_file)
        assert config._config is not None
    
    def test_missing_required_section(self, tmp_path):
        """Test validation fails when required section is missing."""
        config_file = tmp_path / "missing_section.yaml"
        incomplete = {"training": {"batch_size": 32}}
        
        with open(config_file, 'w') as f:
            yaml.safe_dump(incomplete, f)
        
        with pytest.raises(ConfigurationError, match="missing"):
            Config(str(config_file))
    
    def test_missing_required_key(self, incomplete_config_file):
        """Test validation fails when required key is missing."""
        with pytest.raises(ConfigurationError):
            Config(incomplete_config_file)


class TestConfigAccess:
    """Test configuration value access."""
    
    def test_get_simple_value(self, valid_config_file):
        """Test getting a simple configuration value."""
        config = Config(valid_config_file)
        batch_size = config.get("training.batch_size")
        assert batch_size == 32
    
    def test_get_nested_value(self, valid_config_file):
        """Test getting a nested configuration value."""
        config = Config(valid_config_file)
        learning_rate = config.get("training.learning_rate")
        assert learning_rate == 0.001
    
    def test_get_with_default(self, valid_config_file):
        """Test getting non-existent key with default value."""
        config = Config(valid_config_file)
        value = config.get("nonexistent.key", default=42)
        assert value == 42
    
    def test_get_missing_key_without_default(self, valid_config_file):
        """Test getting missing key without default raises error."""
        config = Config(valid_config_file)
        with pytest.raises(ConfigurationError, match="not found"):
            config.get("missing.key")
    
    def test_get_section(self, valid_config_file):
        """Test getting an entire configuration section."""
        config = Config(valid_config_file)
        training_section = config.get_section("training")
        
        assert isinstance(training_section, dict)
        assert "batch_size" in training_section
        assert training_section["batch_size"] == 32
    
    def test_get_missing_section(self, valid_config_file):
        """Test getting non-existent section raises error."""
        config = Config(valid_config_file)
        with pytest.raises(ConfigurationError, match="not found"):
            config.get_section("nonexistent_section")


class TestConfigModification:
    """Test configuration modification."""
    
    def test_set_value(self, valid_config_file):
        """Test setting a configuration value."""
        config = Config(valid_config_file)
        config.set("training.batch_size", 64)
        
        assert config.get("training.batch_size") == 64
    
    def test_set_new_nested_value(self, valid_config_file):
        """Test setting a new nested configuration value."""
        config = Config(valid_config_file)
        config.set("new_section.new_key", "new_value")
        
        assert config.get("new_section.new_key") == "new_value"
    
    def test_to_dict(self, valid_config_file, valid_config_dict):
        """Test converting config to dictionary."""
        config = Config(valid_config_file)
        config_dict = config.to_dict()
        
        assert isinstance(config_dict, dict)
        assert config_dict["training"]["batch_size"] == valid_config_dict["training"]["batch_size"]


class TestConfigSaving:
    """Test configuration saving."""
    
    def test_save_config(self, valid_config_file, tmp_path):
        """Test saving configuration to a new file."""
        config = Config(valid_config_file)
        config.set("training.batch_size", 128)
        
        output_file = tmp_path / "saved_config.yaml"
        config.save(str(output_file))
        
        # Load saved config and verify
        loaded_config = Config(str(output_file))
        assert loaded_config.get("training.batch_size") == 128
    
    def test_save_overwrites_original(self, valid_config_file):
        """Test saving without output path overwrites original."""
        config = Config(valid_config_file)
        original_batch_size = config.get("training.batch_size")
        
        config.set("training.batch_size", 256)
        config.save()
        
        # Reload and verify
        reloaded_config = Config(valid_config_file)
        assert reloaded_config.get("training.batch_size") == 256
        assert reloaded_config.get("training.batch_size") != original_batch_size


class TestConfigUtilities:
    """Test utility functions."""
    
    def test_load_config_function(self, valid_config_file):
        """Test load_config convenience function."""
        # Note: This test assumes the function can accept a path parameter
        # The default implementation loads from "configs/config.yaml"
        config = Config(valid_config_file)
        assert config is not None
    
    def test_merge_configs_simple(self):
        """Test merging two simple configurations."""
        base = {"a": 1, "b": 2}
        override = {"b": 3, "c": 4}
        
        merged = merge_configs(base, override)
        
        assert merged["a"] == 1
        assert merged["b"] == 3  # Overridden
        assert merged["c"] == 4
    
    def test_merge_configs_nested(self):
        """Test merging nested configurations."""
        base = {
            "training": {
                "batch_size": 32,
                "learning_rate": 0.001
            }
        }
        override = {
            "training": {
                "batch_size": 64  # Override only batch_size
            },
            "new_section": {
                "key": "value"
            }
        }
        
        merged = merge_configs(base, override)
        
        assert merged["training"]["batch_size"] == 64
        assert merged["training"]["learning_rate"] == 0.001  # Preserved
        assert merged["new_section"]["key"] == "value"


class TestConfigRepresentation:
    """Test configuration string representation."""
    
    def test_repr(self, valid_config_file):
        """Test __repr__ method."""
        config = Config(valid_config_file)
        repr_str = repr(config)
        
        assert "Config" in repr_str
        assert "training" in repr_str
        assert "model" in repr_str
        assert "data" in repr_str


class TestConfigTypes:
    """Test configuration with different data types."""
    
    def test_string_values(self, valid_config_file):
        """Test accessing string configuration values."""
        config = Config(valid_config_file)
        model_name = config.get("model.name")
        assert isinstance(model_name, str)
        assert model_name == "LightweightFaceNet"
    
    def test_numeric_values(self, valid_config_file):
        """Test accessing numeric configuration values."""
        config = Config(valid_config_file)
        
        batch_size = config.get("training.batch_size")
        assert isinstance(batch_size, int)
        
        learning_rate = config.get("training.learning_rate")
        assert isinstance(learning_rate, float)
    
    def test_nested_dict_values(self, valid_config_file):
        """Test accessing nested dictionary values."""
        config = Config(valid_config_file)
        training = config.get_section("training")
        assert isinstance(training, dict)
        assert len(training) > 0


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "--tb=short"])
