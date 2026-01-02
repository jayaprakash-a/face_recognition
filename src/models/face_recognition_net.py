"""
Lightweight Face Recognition Network.

This module implements a lightweight CNN architecture for face recognition
with dropout regularization for deployment on resource-constrained devices.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class ConvBlock(nn.Module):
    """
    Convolutional block with Conv2d, BatchNorm, ReLU, and optional Dropout.
    """
    
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: int = 3,
                 stride: int = 1,
                 padding: int = 1,
                 dropout: float = 0.0):
        """
        Initialize convolutional block.
        
        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            kernel_size: Size of convolutional kernel.
            stride: Stride for convolution.
            padding: Padding for convolution.
            dropout: Dropout probability.
        """
        super(ConvBlock, self).__init__()
        
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.dropout = None
        if dropout > 0:
            self.dropout = nn.Dropout2d(p=dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        
        if self.dropout is not None:
            x = self.dropout(x)
        
        return x


class LightweightFaceNet(nn.Module):
    """
    Lightweight CNN for face recognition.
    
    Architecture:
    - Multiple convolutional blocks with increasing channels
    - Max pooling for spatial dimension reduction
    - Global average pooling
    - Fully connected layers with dropout
    - Output: Embedding vector or class logits
    """
    
    def __init__(self,
                 num_classes: int,
                 embedding_dim: int = 128,
                 dropout: float = 0.2,
                 input_size: int = 112,
                 num_channels: int = 3):
        """
        Initialize the lightweight face recognition network.
        
        Args:
            num_classes: Number of identity classes.
            embedding_dim: Dimension of face embedding vector.
            dropout: Dropout probability.
            input_size: Input image size (assumes square images).
            num_channels: Number of input channels (3 for RGB).
        """
        super(LightweightFaceNet, self).__init__()
        
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.dropout = dropout
        self.input_size = input_size
        
        # Convolutional layers
        # Block 1: 3 -> 32
        self.conv1 = ConvBlock(num_channels, 32, kernel_size=3, stride=1, padding=1, dropout=0)
        self.conv2 = ConvBlock(32, 32, kernel_size=3, stride=1, padding=1, dropout=0)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 112 -> 56
        
        # Block 2: 32 -> 64
        self.conv3 = ConvBlock(32, 64, kernel_size=3, stride=1, padding=1, dropout=dropout)
        self.conv4 = ConvBlock(64, 64, kernel_size=3, stride=1, padding=1, dropout=0)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 56 -> 28
        
        # Block 3: 64 -> 128
        self.conv5 = ConvBlock(64, 128, kernel_size=3, stride=1, padding=1, dropout=dropout)
        self.conv6 = ConvBlock(128, 128, kernel_size=3, stride=1, padding=1, dropout=0)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)  # 28 -> 14
        
        # Block 4: 128 -> 256
        self.conv7 = ConvBlock(128, 256, kernel_size=3, stride=1, padding=1, dropout=dropout)
        self.conv8 = ConvBlock(256, 256, kernel_size=3, stride=1, padding=1, dropout=0)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)  # 14 -> 7
        
        # Global Average Pooling
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        
        # Fully connected layers for embedding
        self.fc1 = nn.Linear(256, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.dropout_fc1 = nn.Dropout(p=dropout)
        
        self.fc_embedding = nn.Linear(512, embedding_dim)
        self.bn_embedding = nn.BatchNorm1d(embedding_dim)
        
        # Classification head
        self.fc_classifier = nn.Linear(embedding_dim, num_classes)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor, return_embedding: bool = False) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, channels, height, width).
            return_embedding: If True, return embedding instead of logits.
            
        Returns:
            Class logits or embedding vector.
        """
        # Convolutional blocks
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.pool1(x)
        
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.pool2(x)
        
        x = self.conv5(x)
        x = self.conv6(x)
        x = self.pool3(x)
        
        x = self.conv7(x)
        x = self.conv8(x)
        x = self.pool4(x)
        
        # Global average pooling
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = self.fc1(x)
        x = self.bn_fc1(x)
        x = F.relu(x)
        x = self.dropout_fc1(x)
        
        # Embedding layer
        embedding = self.fc_embedding(x)
        embedding = self.bn_embedding(embedding)
        
        if return_embedding:
            return embedding
        
        # Classification
        logits = self.fc_classifier(embedding)
        
        return logits
    
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get face embedding vector.
        
        Args:
            x: Input tensor of shape (batch_size, channels, height, width).
            
        Returns:
            Embedding vector of shape (batch_size, embedding_dim).
        """
        return self.forward(x, return_embedding=True)
    
    def get_num_parameters(self) -> int:
        """
        Get total number of trainable parameters.
        
        Returns:
            Number of parameters.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class FaceRecognitionModel(nn.Module):
    """
    Wrapper class for face recognition models.
    
    Provides a unified interface for different model architectures.
    """
    
    def __init__(self,
                 model_name: str = "lightweight",
                 num_classes: int = 10,
                 **kwargs):
        """
        Initialize face recognition model.
        
        Args:
            model_name: Name of the model architecture.
            num_classes: Number of identity classes.
            **kwargs: Additional arguments for the model.
        """
        super(FaceRecognitionModel, self).__init__()
        
        if model_name.lower() == "lightweight":
            self.model = LightweightFaceNet(num_classes=num_classes, **kwargs)
        else:
            raise ValueError(f"Unknown model: {model_name}")
    
    def forward(self, x: torch.Tensor, return_embedding: bool = False) -> torch.Tensor:
        """Forward pass."""
        return self.model.forward(x, return_embedding=return_embedding)
    
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Get embedding vector."""
        return self.model.get_embedding(x)
    
    def get_num_parameters(self) -> int:
        """Get number of parameters."""
        return self.model.get_num_parameters()


def create_model(config: dict) -> FaceRecognitionModel:
    """
    Create a face recognition model from configuration.
    
    Args:
        config: Configuration dictionary.
        
    Returns:
        Face recognition model.
    """
    model_config = config.get('model', {})
    
    model = FaceRecognitionModel(
        model_name=model_config.get('name', 'lightweight'),
        num_classes=config.get('num_classes', 10),
        embedding_dim=model_config.get('embedding_dim', 128),
        dropout=model_config.get('dropout', 0.2),
        input_size=model_config.get('input_size', 112),
        num_channels=model_config.get('num_channels', 3)
    )
    
    return model


if __name__ == "__main__":
    # Test the model
    print("Testing LightweightFaceNet...")
    
    model = LightweightFaceNet(num_classes=10, embedding_dim=128, dropout=0.2)
    print(f"Number of parameters: {model.get_num_parameters():,}")
    
    # Test forward pass
    x = torch.randn(4, 3, 112, 112)
    
    # Get logits
    logits = model(x)
    print(f"Logits shape: {logits.shape}")  # Should be (4, 10)
    
    # Get embeddings
    embeddings = model.get_embedding(x)
    print(f"Embeddings shape: {embeddings.shape}")  # Should be (4, 128)
    
    print("\nModel architecture:")
    print(model)
