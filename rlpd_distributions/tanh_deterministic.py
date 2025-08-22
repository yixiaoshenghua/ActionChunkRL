from typing import Type
import torch
import torch.nn as nn
import numpy as np


def default_init():
    """Default initialization function that mimics the original behavior."""
    return nn.init.xavier_uniform_


class TanhDeterministic(nn.Module):
    """Deterministic policy network with tanh activation output."""
    
    def __init__(self, base_cls: Type[nn.Module], action_dim: int):
        super().__init__()
        self.base_cls = base_cls
        self.action_dim = action_dim
        
        # Initialize base network
        self.base_network = self.base_cls()
        
        # Output dense layer for means
        self.output_dense_mean = nn.Linear(
            self._get_base_output_dim(), 
            self.action_dim
        )
        
        # Apply default initialization
        default_init()(self.output_dense_mean.weight)
        nn.init.zeros_(self.output_dense_mean.bias)
    
    def _get_base_output_dim(self):
        """Get output dimension of the base network."""
        # Create a dummy input to determine output size
        dummy_input = torch.randn(1, 10)  # Assume input dim of 10
        try:
            with torch.no_grad():
                dummy_output = self.base_network(dummy_input)
                if isinstance(dummy_output, torch.Tensor):
                    return dummy_output.shape[-1]
                else:
                    return dummy_output[-1].shape[-1]
        except:
            # Fallback: try to infer from the last layer
            for module in reversed(list(self.base_network.modules())):
                if isinstance(module, nn.Linear):
                    return module.out_features
            # Default fallback
            return 256
    
    def forward(self, inputs: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """Forward pass through the network.
        
        Args:
            inputs: Input tensor
            *args: Additional positional arguments
            **kwargs: Additional keyword arguments
            
        Returns:
            Action tensor with tanh activation applied
        """
        x = self.base_network(inputs, *args, **kwargs)
        
        means = self.output_dense_mean(x)
        means = torch.tanh(means)
        
        return means

if __name__ == "__main__":
    # Example base network classes for testing
    class SimpleFC(nn.Module):
        """Simple fully connected network."""
        
        def __init__(self, input_dim: int = 10, hidden_dims: list = [256, 256]):
            super().__init__()
            layers = []
            prev_dim = input_dim
            
            for hidden_dim in hidden_dims:
                layers.extend([
                    nn.Linear(prev_dim, hidden_dim),
                    nn.ReLU()
                ])
                prev_dim = hidden_dim
                
            self.network = nn.Sequential(*layers)
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.network(x)


    class CNNBase(nn.Module):
        """Simple CNN base network."""
        
        def __init__(self, input_channels: int = 3):
            super().__init__()
            self.conv_layers = nn.Sequential(
                nn.Conv2d(input_channels, 32, 3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((4, 4))
            )
            self.fc = nn.Linear(64 * 4 * 4, 256)
            
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.conv_layers(x)
            x = x.view(x.size(0), -1)
            return self.fc(x)
    

    # Test with simple FC base network
    print("Testing TanhDeterministic with SimpleFC base network...")
    
    # Create base network class
    class TestFC(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(10, 256),
                nn.ReLU(),
                nn.Linear(256, 256),
                nn.ReLU()
            )
        
        def forward(self, x):
            return self.layers(x)
    
    # Test basic functionality
    action_dim = 4
    policy = TanhDeterministic(TestFC, action_dim)
    
    # Test forward pass
    batch_size = 5
    input_dim = 10
    test_input = torch.randn(batch_size, input_dim)
    
    output = policy(test_input)
    print(f"Input shape: {test_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min().item():.3f}, {output.max().item():.3f}]")
    
    # Verify tanh constraint
    assert output.shape == (batch_size, action_dim), f"Expected shape ({batch_size}, {action_dim}), got {output.shape}"
    assert torch.all(output >= -1.0) and torch.all(output <= 1.0), "Output should be in [-1, 1] range due to tanh"
    
    print("✓ Basic functionality test passed")
    
    # Test with different input sizes
    print("\nTesting with different input sizes...")
    for batch_size in [1, 10, 32]:
        test_input = torch.randn(batch_size, input_dim)
        output = policy(test_input)
        assert output.shape == (batch_size, action_dim)
    print("✓ Different batch sizes test passed")
    
    # Test gradient flow
    print("\nTesting gradient flow...")
    test_input = torch.randn(1, input_dim, requires_grad=True)
    output = policy(test_input)
    loss = output.sum()
    loss.backward()
    
    assert test_input.grad is not None, "Gradients should flow to input"
    assert not torch.allclose(test_input.grad, torch.zeros_like(test_input.grad)), "Gradients should be non-zero"
    print("✓ Gradient flow test passed")
    
    # Test with CNN base network
    print("\nTesting with CNN base network...")
    
    class TestCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten()
            )
            self.fc = nn.Linear(16, 128)
        
        def forward(self, x):
            x = self.conv(x)
            return self.fc(x)
    
    cnn_policy = TanhDeterministic(TestCNN, action_dim)
    test_image = torch.randn(2, 3, 32, 32)
    cnn_output = cnn_policy(test_image)
    
    assert cnn_output.shape == (2, action_dim)
    assert torch.all(cnn_output >= -1.0) and torch.all(cnn_output <= 1.0)
    print("✓ CNN base network test passed")
    
    # Test parameter initialization
    print("\nTesting parameter initialization...")
    for name, param in policy.named_parameters():
        if 'weight' in name and param.dim() >= 2:
            # Check if weights are not all zeros (indicating proper initialization)
            assert not torch.allclose(param, torch.zeros_like(param)), f"Weights in {name} should be initialized"
    print("✓ Parameter initialization test passed")
    
    print("\n✅ All tests passed successfully!")