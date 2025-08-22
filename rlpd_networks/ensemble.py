from typing import Type, Dict, Any, Optional
import torch
import torch.nn as nn
import numpy as np


class Ensemble(nn.Module):
    """Ensemble of neural networks that can be evaluated in parallel."""
    
    def __init__(self, net_cls: Type[nn.Module], num: int = 2):
        super().__init__()
        self.net_cls = net_cls
        self.num = num
        
        # Create ensemble of networks
        self.networks = nn.ModuleList([
            self.net_cls() for _ in range(self.num)
        ])
    
    def forward(self, *args):
        """Forward pass through all networks in the ensemble.
        
        Args:
            *args: Arguments to pass to each network
            
        Returns:
            Tensor with outputs from all networks stacked along dimension 0
        """
        outputs = []
        for network in self.networks:
            output = network(*args)
            outputs.append(output)
        
        # Stack outputs along the first dimension (ensemble dimension)
        return torch.stack(outputs, dim=0)


def subsample_ensemble(key: Optional[int], params: Dict[str, Any], 
                      num_sample: Optional[int], num_qs: int) -> Dict[str, Any]:
    """Subsample parameters from an ensemble.
    
    Args:
        key: Random seed for sampling (can be None for deterministic behavior)
        params: Parameter dictionary (state_dict format)
        num_sample: Number of ensemble members to sample. If None, return all.
        num_qs: Total number of ensemble members available
        
    Returns:
        Subsampled parameter dictionary
    """
    if num_sample is None:
        return params
    
    # Generate indices for subsampling
    all_indices = np.arange(num_qs)
    
    if key is not None:
        np.random.seed(key)
    
    # Sample without replacement
    selected_indices = np.random.choice(
        all_indices, size=num_sample, replace=False
    )
    selected_indices = torch.from_numpy(selected_indices)
    
    # Subsample parameters
    subsampled_params = {}
    
    for param_name, param_value in params.items():
        if isinstance(param_value, torch.Tensor):
            # If parameter has ensemble dimension as first dimension
            if param_value.shape[0] == num_qs:
                subsampled_params[param_name] = param_value[selected_indices]
            else:
                subsampled_params[param_name] = param_value
        elif isinstance(param_value, dict):
            # Handle nested parameter dictionaries (like "Ensemble_0")
            if param_name == "Ensemble_0" or "ensemble" in param_name.lower():
                subsampled_nested = {}
                for nested_name, nested_value in param_value.items():
                    if isinstance(nested_value, torch.Tensor) and nested_value.shape[0] == num_qs:
                        subsampled_nested[nested_name] = nested_value[selected_indices]
                    else:
                        subsampled_nested[nested_name] = nested_value
                subsampled_params[param_name] = subsampled_nested
            else:
                subsampled_params[param_name] = param_value
        else:
            subsampled_params[param_name] = param_value
    
    return subsampled_params


def apply_ensemble_function(ensemble_model: Ensemble, func, *args, **kwargs):
    """Apply a function to each network in the ensemble.
    
    Args:
        ensemble_model: Ensemble model
        func: Function to apply to each network
        *args: Arguments to pass to the function
        **kwargs: Keyword arguments to pass to the function
        
    Returns:
        List of results from applying func to each network
    """
    results = []
    for network in ensemble_model.networks:
        result = func(network, *args, **kwargs)
        results.append(result)
    return results


def get_ensemble_predictions(ensemble_model: Ensemble, input_data: torch.Tensor, 
                           reduce: str = "none") -> torch.Tensor:
    """Get predictions from ensemble with optional reduction.
    
    Args:
        ensemble_model: Ensemble model
        input_data: Input tensor
        reduce: Reduction method ("mean", "std", "none")
        
    Returns:
        Ensemble predictions, optionally reduced
    """
    predictions = ensemble_model(input_data)
    
    if reduce == "mean":
        return predictions.mean(dim=0)
    elif reduce == "std":
        return predictions.std(dim=0)
    elif reduce == "none":
        return predictions
    else:
        raise ValueError(f"Unknown reduce method: {reduce}")


if __name__ == "__main__":
    print("Testing Ensemble implementation...")
    
    # Define test network class
    class TestNetwork(nn.Module):
        def __init__(self, input_dim: int = 10, hidden_dim: int = 64, output_dim: int = 1):
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_dim)
            )
        
        def forward(self, x):
            return self.network(x)
    
    # Test 1: Basic ensemble functionality
    print("\n1. Testing basic ensemble functionality...")
    num_networks = 3
    ensemble = Ensemble(TestNetwork, num=num_networks)
    
    batch_size = 5
    input_dim = 10
    test_input = torch.randn(batch_size, input_dim)
    
    output = ensemble(test_input)
    print(f"Input shape: {test_input.shape}")
    print(f"Ensemble output shape: {output.shape}")
    
    # Check output shape: (num_networks, batch_size, output_dim)
    expected_shape = (num_networks, batch_size, 1)
    assert output.shape == expected_shape, f"Expected {expected_shape}, got {output.shape}"
    print("✓ Basic ensemble functionality test passed")
    
    # Test 2: Different networks produce different outputs
    print("\n2. Testing ensemble diversity...")
    # Each network should produce different outputs (with high probability)
    outputs_are_different = False
    for i in range(num_networks):
        for j in range(i+1, num_networks):
            if not torch.allclose(output[i], output[j], atol=1e-3):
                outputs_are_different = True
                break
        if outputs_are_different:
            break
    
    assert outputs_are_different, "Networks in ensemble should produce different outputs"
    print("✓ Ensemble diversity test passed")
    
    # Test 3: Subsample ensemble function
    print("\n3. Testing subsample_ensemble function...")
    
    # Create mock parameters for ensemble
    mock_params = {
        "networks.0.network.0.weight": torch.randn(64, 10),
        "networks.0.network.0.bias": torch.randn(64),
        "networks.1.network.0.weight": torch.randn(64, 10),
        "networks.1.network.0.bias": torch.randn(64),
        "networks.2.network.0.weight": torch.randn(64, 10),
        "networks.2.network.0.bias": torch.randn(64),
    }
    
    # Create ensemble-style parameters (stacked along first dimension)
    ensemble_params = {
        "ensemble_weights": torch.randn(3, 64, 10),  # 3 networks
        "ensemble_bias": torch.randn(3, 64),
    }
    
    # Test subsampling
    subsampled = subsample_ensemble(
        key=42, 
        params=ensemble_params, 
        num_sample=2, 
        num_qs=3
    )
    
    print(f"Original ensemble weights shape: {ensemble_params['ensemble_weights'].shape}")
    print(f"Subsampled ensemble weights shape: {subsampled['ensemble_weights'].shape}")
    
    assert subsampled['ensemble_weights'].shape[0] == 2, "Should subsample to 2 networks"
    assert subsampled['ensemble_bias'].shape[0] == 2, "Should subsample to 2 networks"
    print("✓ Subsample ensemble test passed")
    
    # Test 4: Subsample with None (no subsampling)
    print("\n4. Testing subsample with num_sample=None...")
    no_subsample = subsample_ensemble(
        key=42,
        params=ensemble_params,
        num_sample=None,
        num_qs=3
    )
    
    assert torch.equal(no_subsample['ensemble_weights'], ensemble_params['ensemble_weights'])
    print("✓ No subsampling test passed")
    
    # Test 5: Gradient flow through ensemble
    print("\n5. Testing gradient flow...")
    test_input_grad = torch.randn(batch_size, input_dim, requires_grad=True)
    ensemble_grad = Ensemble(TestNetwork, num=2)
    
    output_grad = ensemble_grad(test_input_grad)
    loss = output_grad.sum()
    loss.backward()
    
    assert test_input_grad.grad is not None, "Gradients should flow through ensemble"
    assert not torch.allclose(test_input_grad.grad, torch.zeros_like(test_input_grad.grad))
    print("✓ Gradient flow test passed")
    
    # Test 6: Ensemble predictions utility function
    print("\n6. Testing ensemble predictions utility...")
    ensemble_util = Ensemble(TestNetwork, num=4)
    test_data = torch.randn(3, 10)
    
    # Test different reduction methods
    pred_none = get_ensemble_predictions(ensemble_util, test_data, reduce="none")
    pred_mean = get_ensemble_predictions(ensemble_util, test_data, reduce="mean")
    pred_std = get_ensemble_predictions(ensemble_util, test_data, reduce="std")
    
    print(f"Raw predictions shape: {pred_none.shape}")
    print(f"Mean predictions shape: {pred_mean.shape}")
    print(f"Std predictions shape: {pred_std.shape}")
    
    assert pred_none.shape == (4, 3, 1)  # (num_networks, batch_size, output_dim)
    assert pred_mean.shape == (3, 1)     # (batch_size, output_dim)
    assert pred_std.shape == (3, 1)      # (batch_size, output_dim)
    print("✓ Ensemble predictions utility test passed")
    
    # Test 7: Apply function to ensemble
    print("\n7. Testing apply_ensemble_function...")
    
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters())
    
    param_counts = apply_ensemble_function(ensemble, count_parameters)
    print(f"Parameter counts for each network: {param_counts}")
    
    # All networks should have the same number of parameters
    assert all(count == param_counts[0] for count in param_counts)
    assert len(param_counts) == num_networks
    print("✓ Apply function to ensemble test passed")
    
    # Test 8: Subsample with nested parameters
    print("\n8. Testing subsample with nested parameters...")
    nested_params = {
        "Ensemble_0": {
            "layer1.weight": torch.randn(5, 64, 10),
            "layer1.bias": torch.randn(5, 64),
        },
        "other_param": torch.randn(10, 5)
    }
    
    nested_subsampled = subsample_ensemble(
        key=123,
        params=nested_params,
        num_sample=3,
        num_qs=5
    )
    
    assert nested_subsampled["Ensemble_0"]["layer1.weight"].shape[0] == 3
    assert nested_subsampled["Ensemble_0"]["layer1.bias"].shape[0] == 3
    assert torch.equal(nested_subsampled["other_param"], nested_params["other_param"])
    print("✓ Nested parameters subsampling test passed")
    
    # Test 9: Different network architectures
    print("\n9. Testing with different network architecture...")
    
    class ConvNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 16, 3, padding=1)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(16, 1)
        
        def forward(self, x):
            x = torch.relu(self.conv(x))
            x = self.pool(x)
            x = x.view(x.size(0), -1)
            return self.fc(x)
    
    conv_ensemble = Ensemble(ConvNetwork, num=2)
    conv_input = torch.randn(2, 3, 32, 32)
    conv_output = conv_ensemble(conv_input)
    
    assert conv_output.shape == (2, 2, 1)  # (num_networks, batch_size, output_dim)
    print("✓ Different architecture test passed")
    
    print("\n✅ All tests passed successfully!")
    print("✅ Ensemble implementation correctly handles multiple networks in parallel")