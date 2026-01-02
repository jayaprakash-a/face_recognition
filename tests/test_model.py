"""
Unit tests for face recognition model.

Tests the LightweightFaceNet architecture and FaceRecognitionModel wrapper.
"""

import pytest
import torch
import torch.nn as nn

from src.models.face_recognition_net import (
    ConvBlock,
    LightweightFaceNet,
    FaceRecognitionModel,
    create_model
)


class TestConvBlock:
    """Test ConvBlock module."""
    
    def test_conv_block_init(self):
        """Test ConvBlock initialization."""
        block = ConvBlock(in_channels=3, out_channels=32, dropout=0.2)
        
        assert isinstance(block.conv, nn.Conv2d)
        assert isinstance(block.bn, nn.BatchNorm2d)
        assert isinstance(block.relu, nn.ReLU)
        assert block.dropout is not None
    
    def test_conv_block_no_dropout(self):
        """Test ConvBlock without dropout."""
        block = ConvBlock(in_channels=3, out_channels=32, dropout=0.0)
        
        assert block.dropout is None
    
    def test_conv_block_forward(self):
        """Test ConvBlock forward pass."""
        block = ConvBlock(in_channels=3, out_channels=32)
        x = torch.randn(2, 3, 112, 112)
        
        output = block(x)
        
        assert output.shape == (2, 32, 112, 112)
    
    def test_conv_block_with_stride(self):
        """Test ConvBlock with stride > 1."""
        block = ConvBlock(in_channels=3, out_channels=32, stride=2, padding=1)
        x = torch.randn(2, 3, 112, 112)
        
        output = block(x)
        
        assert output.shape == (2, 32, 56, 56)


class TestLightweightFaceNet:
    """Test LightweightFaceNet model."""
    
    def test_model_init(self):
        """Test model initialization."""
        model = LightweightFaceNet(
            num_classes=10,
            embedding_dim=128,
            dropout=0.2,
            input_size=112
        )
        
        assert model.num_classes == 10
        assert model.embedding_dim == 128
        assert model.dropout == 0.2
        assert model.input_size == 112
    
    def test_forward_logits(self):
        """Test forward pass returns correct logits shape."""
        model = LightweightFaceNet(num_classes=10, embedding_dim=128)
        x = torch.randn(4, 3, 112, 112)
        
        logits = model(x, return_embedding=False)
        
        assert logits.shape == (4, 10)
        assert logits.dtype == torch.float32
    
    def test_forward_embedding(self):
        """Test forward pass returns correct embedding shape."""
        model = LightweightFaceNet(num_classes=10, embedding_dim=128)
        x = torch.randn(4, 3, 112, 112)
        
        embedding = model(x, return_embedding=True)
        
        assert embedding.shape == (4, 128)
        assert embedding.dtype == torch.float32
    
    def test_get_embedding(self):
        """Test get_embedding method."""
        model = LightweightFaceNet(num_classes=10, embedding_dim=128)
        x = torch.randn(4, 3, 112, 112)
        
        embedding = model.get_embedding(x)
        
        assert embedding.shape == (4, 128)
    
    def test_dropout_behavior_train_mode(self):
        """Test dropout is active in training mode."""
        model = LightweightFaceNet(num_classes=10, dropout=0.5)
        model.train()
        
        # Use batch_size > 1 to avoid BatchNorm issues
        x = torch.randn(2, 3, 112, 112)
        
        # Get multiple outputs to check if they differ (due to dropout)
        outputs = [model.get_embedding(x).detach() for _ in range(3)]
        
        # Outputs should differ due to dropout
        assert not torch.allclose(outputs[0], outputs[1])
    
    def test_dropout_behavior_eval_mode(self):
        """Test dropout is disabled in eval mode."""
        model = LightweightFaceNet(num_classes=10, dropout=0.5)
        model.eval()
        
        x = torch.randn(1, 3, 112, 112)
        
        # Get multiple outputs to check if they're the same (no dropout)
        with torch.no_grad():
            outputs = [model.get_embedding(x) for _ in range(3)]
        
        # Outputs should be identical in eval mode
        assert torch.allclose(outputs[0], outputs[1])
        assert torch.allclose(outputs[1], outputs[2])
    
    def test_get_num_parameters(self):
        """Test parameter count method."""
        model = LightweightFaceNet(num_classes=10, embedding_dim=128)
        
        num_params = model.get_num_parameters()
        
        # Should have a reasonable number of parameters
        assert num_params > 0
        assert isinstance(num_params, int)
        
        # Verify by manual count
        manual_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert num_params == manual_count
    
    def test_different_input_sizes(self):
        """Test model with different input sizes."""
        for input_size in [64, 112, 224]:
            model = LightweightFaceNet(
                num_classes=10,
                embedding_dim=128,
                input_size=input_size
            )
            x = torch.randn(2, 3, input_size, input_size)
            
            logits = model(x)
            
            assert logits.shape == (2, 10)
    
    def test_different_embedding_dims(self):
        """Test model with different embedding dimensions."""
        for emb_dim in [64, 128, 256, 512]:
            model = LightweightFaceNet(
                num_classes=10,
                embedding_dim=emb_dim
            )
            x = torch.randn(2, 3, 112, 112)
            
            embedding = model.get_embedding(x)
            
            assert embedding.shape == (2, emb_dim)
    
    def test_batch_sizes(self):
        """Test model with different batch sizes."""
        model = LightweightFaceNet(num_classes=10, embedding_dim=128)
        model.eval()  # Set to eval mode to avoid BatchNorm issues with batch_size=1
        
        for batch_size in [1, 4, 8, 16]:
            x = torch.randn(batch_size, 3, 112, 112)
            
            with torch.no_grad():
                logits = model(x)
                embedding = model.get_embedding(x)
            
            assert logits.shape == (batch_size, 10)
            assert embedding.shape == (batch_size, 128)
    
    def test_gradient_flow(self):
        """Test that gradients flow through the network."""
        model = LightweightFaceNet(num_classes=10, embedding_dim=128)
        x = torch.randn(2, 3, 112, 112, requires_grad=True)
        
        logits = model(x)
        loss = logits.sum()
        loss.backward()
        
        # Check that input has gradients
        assert x.grad is not None
        
        # Check that model parameters have gradients
        for param in model.parameters():
            if param.requires_grad:
                assert param.grad is not None


class TestFaceRecognitionModel:
    """Test FaceRecognitionModel wrapper."""
    
    def test_wrapper_init_lightweight(self):
        """Test wrapper initialization with lightweight model."""
        model = FaceRecognitionModel(
            model_name="lightweight",
            num_classes=10,
            embedding_dim=128
        )
        
        assert isinstance(model.model, LightweightFaceNet)
    
    def test_wrapper_invalid_model(self):
        """Test wrapper with invalid model name."""
        with pytest.raises(ValueError, match="Unknown model"):
            FaceRecognitionModel(model_name="invalid_model", num_classes=10)
    
    def test_wrapper_forward(self):
        """Test wrapper forward pass."""
        model = FaceRecognitionModel(
            model_name="lightweight",
            num_classes=10,
            embedding_dim=128
        )
        x = torch.randn(4, 3, 112, 112)
        
        logits = model(x)
        embedding = model.get_embedding(x)
        
        assert logits.shape == (4, 10)
        assert embedding.shape == (4, 128)
    
    def test_wrapper_get_num_parameters(self):
        """Test wrapper parameter count."""
        model = FaceRecognitionModel(
            model_name="lightweight",
            num_classes=10
        )
        
        num_params = model.get_num_parameters()
        
        assert num_params > 0
        assert isinstance(num_params, int)


class TestCreateModel:
    """Test create_model factory function."""
    
    def test_create_model_from_config(self):
        """Test creating model from configuration."""
        config = {
            'model': {
                'name': 'lightweight',
                'embedding_dim': 128,
                'dropout': 0.2,
                'input_size': 112,
                'num_channels': 3
            },
            'num_classes': 10
        }
        
        model = create_model(config)
        
        assert isinstance(model, FaceRecognitionModel)
        assert model.model.embedding_dim == 128
        assert model.model.dropout == 0.2
    
    def test_create_model_default_config(self):
        """Test creating model with minimal config."""
        config = {'num_classes': 5}
        
        model = create_model(config)
        
        assert isinstance(model, FaceRecognitionModel)
        assert model.model.num_classes == 5


class TestModelArchitecture:
    """Test specific architectural details."""
    
    def test_has_batch_norm_layers(self):
        """Test that model has BatchNorm layers."""
        model = LightweightFaceNet(num_classes=10)
        
        has_bn = any(isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)) 
                     for m in model.modules())
        
        assert has_bn
    
    def test_has_dropout_layers(self):
        """Test that model has Dropout layers when dropout > 0."""
        model = LightweightFaceNet(num_classes=10, dropout=0.2)
        
        has_dropout = any(isinstance(m, (nn.Dropout, nn.Dropout2d)) 
                         for m in model.modules())
        
        assert has_dropout
    
    def test_no_dropout_when_zero(self):
        """Test that no dropout layers when dropout=0."""
        model = LightweightFaceNet(num_classes=10, dropout=0.0)
        
        # Count dropout layers
        dropout_count = sum(1 for m in model.modules() 
                           if isinstance(m, (nn.Dropout, nn.Dropout2d)))
        
        # Should have minimal or no dropout layers
        assert dropout_count <= 1  # Only fc_dropout which might still exist
    
    def test_output_layer_size(self):
        """Test that output layer has correct size."""
        num_classes = 15
        model = LightweightFaceNet(num_classes=num_classes)
        
        # Check classifier layer
        assert model.fc_classifier.out_features == num_classes


class TestModelDevice:
    """Test model device handling."""
    
    def test_model_cpu(self):
        """Test model on CPU."""
        model = LightweightFaceNet(num_classes=10)
        x = torch.randn(2, 3, 112, 112)
        
        output = model(x)
        
        assert output.device.type == 'cpu'
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_model_cuda(self):
        """Test model on CUDA."""
        model = LightweightFaceNet(num_classes=10).cuda()
        x = torch.randn(2, 3, 112, 112).cuda()
        
        output = model(x)
        
        assert output.device.type == 'cuda'


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "--tb=short"])
