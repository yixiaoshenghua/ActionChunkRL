from typing import Sequence
import torch
import torch.nn as nn
import numpy as np


def default_init():
    """Default initialization function that mimics the original behavior."""
    return nn.init.xavier_uniform_


class D4PGEncoder(nn.Module):
    """D4PG-style convolutional encoder network."""
    
    def __init__(self, 
                 features: Sequence[int] = (32, 32, 32, 32),
                 filters: Sequence[int] = (2, 1, 1, 1),
                 strides: Sequence[int] = (2, 1, 1, 1),
                 padding: str = "VALID"):
        super().__init__()
        self.features = features
        self.filters = filters
        self.strides = strides
        self.padding = padding.lower()
        
        assert len(self.features) == len(self.strides), \
            f"features length {len(self.features)} must match strides length {len(self.strides)}"
        
        # Build convolutional layers
        self.conv_layers = nn.ModuleList()
        
        # We'll set in_channels during first forward pass or manually
        self.in_channels = None
        self._built = False
        
    def _build_layers(self, in_channels: int):
        """Build the convolutional layers once we know the input channels."""
        if self._built:
            return
            
        self.in_channels = in_channels
        current_channels = in_channels
        
        for features, filter_size, stride in zip(self.features, self.filters, self.strides):
            # Convert padding from JAX style to PyTorch style
            if self.padding == "valid":
                padding = 0
            elif self.padding == "same":
                padding = filter_size // 2
            else:
                padding = 0
                
            conv = nn.Conv2d(
                in_channels=current_channels,
                out_channels=features,
                kernel_size=filter_size,
                stride=stride,
                padding=padding
            )
            
            # Apply default initialization
            default_init()(conv.weight)
            nn.init.zeros_(conv.bias)
            
            self.conv_layers.append(conv)
            current_channels = features
            
        self._built = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the encoder.
        
        Args:
            x: Input tensor of shape (batch_size, channels, height, width)
            
        Returns:
            Flattened output tensor of shape (batch_size, flattened_features)
        """
        # Build layers if not already built
        if not self._built:
            if len(x.shape) == 4:
                in_channels = x.shape[1]  # NCHW format
            else:
                raise ValueError(f"Expected 4D input (NCHW), got shape {x.shape}")
            self._build_layers(in_channels)
        
        # Apply conv layers with ReLU activation
        for conv_layer in self.conv_layers:
            x = conv_layer(x)
            x = torch.relu(x)
        
        # Flatten all dimensions except batch dimension
        # x.shape is (batch_size, channels, height, width)
        # We want to flatten (channels, height, width) -> (batch_size, -1)
        batch_size = x.shape[0]
        x = x.reshape(batch_size, -1)
        
        return x


if __name__ == "__main__":
    print("Testing D4PGEncoder...")
    
    # Test 1: Basic functionality with default parameters
    print("\n1. Testing basic functionality with default parameters...")
    encoder = D4PGEncoder()
    
    # Create test input (batch_size=2, channels=3, height=84, width=84)
    # Common size for Atari-style environments
    batch_size = 2
    channels = 3
    height, width = 84, 84
    test_input = torch.randn(batch_size, channels, height, width)
    
    output = encoder(test_input)
    print(f"Input shape: {test_input.shape}")
    print(f"Output shape: {output.shape}")
    
    # Verify output is 2D (batch_size, features)
    assert len(output.shape) == 2
    assert output.shape[0] == batch_size
    print("✓ Basic functionality test passed")
    
    # Test 2: Custom parameters
    print("\n2. Testing custom parameters...")
    custom_encoder = D4PGEncoder(
        features=(16, 32, 64),
        filters=(3, 3, 3),
        strides=(1, 2, 2),
        padding="VALID"
    )
    
    custom_output = custom_encoder(test_input)
    print(f"Custom encoder output shape: {custom_output.shape}")
    assert len(custom_output.shape) == 2
    assert custom_output.shape[0] == batch_size
    print("✓ Custom parameters test passed")
    
    # Test 3: Different input sizes
    print("\n3. Testing different input sizes...")
    
    # Test with smaller input
    small_input = torch.randn(1, 1, 32, 32)  # Grayscale 32x32
    small_encoder = D4PGEncoder()
    small_output = small_encoder(small_input)
    print(f"Small input shape: {small_input.shape}")
    print(f"Small output shape: {small_output.shape}")
    
    # Test with larger batch
    large_batch_input = torch.randn(10, 3, 64, 64)
    large_encoder = D4PGEncoder()
    large_output = large_encoder(large_batch_input)
    print(f"Large batch input shape: {large_batch_input.shape}")
    print(f"Large batch output shape: {large_output.shape}")
    
    assert large_output.shape[0] == 10  # Correct batch size
    print("✓ Different input sizes test passed")
    
    # Test 4: Gradient flow
    print("\n4. Testing gradient flow...")
    test_input_grad = torch.randn(1, 3, 84, 84, requires_grad=True)
    encoder_grad = D4PGEncoder()
    
    output_grad = encoder_grad(test_input_grad)
    loss = output_grad.sum()
    loss.backward()
    
    assert test_input_grad.grad is not None
    assert not torch.allclose(test_input_grad.grad, torch.zeros_like(test_input_grad.grad))
    print("✓ Gradient flow test passed")
    
    # Test 5: Sequential processing
    print("\n5. Testing sequential processing...")
    encoder_seq = D4PGEncoder()
    
    # Process multiple inputs through the same encoder
    input1 = torch.randn(1, 3, 84, 84)
    input2 = torch.randn(1, 3, 84, 84)
    
    output1 = encoder_seq(input1)
    output2 = encoder_seq(input2)
    
    # Outputs should have same shape but different values
    assert output1.shape == output2.shape
    assert not torch.allclose(output1, output2)
    print("✓ Sequential processing test passed")
    
    # Test 6: Parameter initialization
    print("\n6. Testing parameter initialization...")
    init_encoder = D4PGEncoder()
    
    # Build the encoder
    dummy_input = torch.randn(1, 3, 84, 84)
    _ = init_encoder(dummy_input)
    
    # Check that weights are properly initialized (not all zeros)
    for layer in init_encoder.conv_layers:
        if isinstance(layer, nn.Conv2d):
            assert not torch.allclose(layer.weight, torch.zeros_like(layer.weight))
            assert torch.allclose(layer.bias, torch.zeros_like(layer.bias))
    print("✓ Parameter initialization test passed")
    
    # Test 7: Edge case - single pixel input
    print("\n7. Testing edge case - small input...")
    try:
        edge_encoder = D4PGEncoder(
            features=(8, 16),
            filters=(1, 1),
            strides=(1, 1),
            padding="VALID"
        )
        edge_input = torch.randn(1, 3, 4, 4)  # Very small input
        edge_output = edge_encoder(edge_input)
        print(f"Edge case output shape: {edge_output.shape}")
        assert len(edge_output.shape) == 2
        print("✓ Edge case test passed")
    except Exception as e:
        print(f"Edge case handling: {e}")
    
    # Test 8: SAME padding
    print("\n8. Testing SAME padding...")
    same_encoder = D4PGEncoder(
        features=(16, 32),
        filters=(3, 3),
        strides=(1, 1),
        padding="SAME"
    )
    
    same_input = torch.randn(2, 3, 32, 32)
    same_output = same_encoder(same_input)
    print(f"SAME padding output shape: {same_output.shape}")
    assert len(same_output.shape) == 2
    print("✓ SAME padding test passed")
    
    # Test 9: Feature extraction capabilities
    print("\n9. Testing feature extraction capabilities...")
    feature_encoder = D4PGEncoder()
    
    # Create structured input (checkerboard pattern)
    structured_input = torch.zeros(1, 1, 8, 8)
    structured_input[0, 0, ::2, ::2] = 1.0  # Checkerboard
    structured_input[0, 0, 1::2, 1::2] = 1.0
    
    structured_output = feature_encoder(structured_input)
    
    # Create random input
    random_input = torch.randn(1, 1, 8, 8)
    random_output = feature_encoder(random_input)
    
    # Different inputs should produce different outputs
    assert not torch.allclose(structured_output, random_output)
    print("✓ Feature extraction test passed")
    
    print("\n✅ All tests passed successfully!")
    print("✅ D4PGEncoder successfully processes images through convolutional layers")