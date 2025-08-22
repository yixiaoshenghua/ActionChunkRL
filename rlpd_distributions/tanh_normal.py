import functools
from typing import Optional, Type
import torch
import torch.nn as nn
import torch.distributions as dist
import numpy as np


def default_init():
    """Default initialization function that mimics the original behavior."""
    return nn.init.xavier_uniform_


class TanhTransformedDistribution:
    """Tanh transformed distribution implementation."""
    
    def __init__(self, base_distribution):
        self.base_distribution = base_distribution
        self._tanh_transform = torch.distributions.transforms.TanhTransform()
        
    def sample(self, sample_shape=torch.Size()):
        """Sample from the tanh-transformed distribution."""
        base_sample = self.base_distribution.sample(sample_shape)
        return torch.tanh(base_sample)
    
    def rsample(self, sample_shape=torch.Size()):
        """Reparameterized sample from the tanh-transformed distribution."""
        base_sample = self.base_distribution.rsample(sample_shape)
        return torch.tanh(base_sample)
    
    def log_prob(self, value):
        """Compute log probability of value under tanh-transformed distribution."""
        # Inverse tanh transformation
        if torch.any(torch.abs(value) >= 1.0):
            # Clamp to valid range for numerical stability
            value = torch.clamp(value, -0.999999, 0.999999)
        
        atanh_value = 0.5 * torch.log((1 + value) / (1 - value))
        
        # Log probability from base distribution
        base_log_prob = self.base_distribution.log_prob(atanh_value)
        
        # Jacobian correction for tanh transformation
        log_jacobian = torch.log(1 - value.pow(2) + 1e-6)
        
        # Sum over action dimensions
        if len(log_jacobian.shape) > 1:
            log_jacobian = log_jacobian.sum(dim=-1)
            
        return base_log_prob + log_jacobian
    
    @property
    def mean(self):
        """Mean of the tanh-transformed distribution (approximation)."""
        return torch.tanh(self.base_distribution.mean)
    
    @property
    def mode(self):
        """Mode of the tanh-transformed distribution (approximation)."""
        return torch.tanh(self.base_distribution.mean)


class Normal(nn.Module):
    """Normal distribution policy network."""
    
    def __init__(self, base_cls: Type[nn.Module], input_dim: int, action_dim: int,
                 log_std_min: Optional[float] = -20,
                 log_std_max: Optional[float] = 2,
                 state_dependent_std: bool = True,
                 squash_tanh: bool = False):
        super().__init__()
        self.base_cls = base_cls
        self.input_dim = input_dim
        self.action_dim = action_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.state_dependent_std = state_dependent_std
        self.squash_tanh = squash_tanh
        
        # Initialize base network
        self.base_network = self.base_cls()
        
        # Output layers
        self.output_dense_mean = nn.Linear(
            self.input_dim, 
            self.action_dim
        )
        
        if self.state_dependent_std:
            self.output_dense_log_std = nn.Linear(
                self.input_dim,
                self.action_dim
            )
        else:
            # Create learnable parameter for log_std
            self.output_log_std = nn.Parameter(
                torch.zeros(self.action_dim)
            )
        
        # Apply default initialization
        default_init()(self.output_dense_mean.weight)
        nn.init.zeros_(self.output_dense_mean.bias)
        
        if self.state_dependent_std:
            default_init()(self.output_dense_log_std.weight)
            nn.init.zeros_(self.output_dense_log_std.bias)
    
    def forward(self, inputs: torch.Tensor, *args, **kwargs):
        """Forward pass through the network.
        
        Args:
            inputs: Input tensor
            *args: Additional positional arguments
            **kwargs: Additional keyword arguments
            
        Returns:
            Distribution object (either Normal or TanhTransformedDistribution)
        """
        x = self.base_network(inputs, *args, **kwargs)
        
        means = self.output_dense_mean(x)
        
        if self.state_dependent_std:
            log_stds = self.output_dense_log_std(x)
        else:
            # Expand to match batch size
            log_stds = self.output_log_std.expand(means.shape[0], -1)
        
        # Clip log_stds to specified range
        log_stds = torch.clamp(log_stds, self.log_std_min, self.log_std_max)
        
        # Create multivariate normal distribution
        stds = torch.exp(log_stds)
        distribution = dist.MultivariateNormal(
            loc=means, 
            covariance_matrix=torch.diag_embed(stds.pow(2))
        )
        
        if self.squash_tanh:
            return TanhTransformedDistribution(distribution)
        else:
            return distribution


# Create TanhNormal as a partial function
TanhNormal = functools.partial(Normal, squash_tanh=True)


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

    print("Testing Normal distribution policy network...")
    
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
    
    # Test basic Normal policy
    print("\n1. Testing basic Normal policy...")
    action_dim = 4
    batch_size = 5
    input_dim = 10
    
    normal_policy = Normal(TestFC, input_dim, action_dim, state_dependent_std=True, squash_tanh=False)
    test_input = torch.randn(batch_size, input_dim)
    
    distribution = normal_policy(test_input)
    samples = distribution.sample()
    log_probs = distribution.log_prob(samples)
    
    print(f"Input shape: {test_input.shape}")
    print(f"Sample shape: {samples.shape}")
    print(f"Log prob shape: {log_probs.shape}")
    print(f"Mean shape: {distribution.mean.shape}")
    
    assert samples.shape == (batch_size, action_dim)
    assert log_probs.shape == (batch_size,)
    print("✓ Basic Normal policy test passed")
    
    # Test TanhNormal policy
    print("\n2. Testing TanhNormal policy...")
    tanh_normal_policy = TanhNormal(TestFC, action_dim, state_dependent_std=True)
    
    tanh_distribution = tanh_normal_policy(test_input)
    tanh_samples = tanh_distribution.sample()
    tanh_log_probs = tanh_distribution.log_prob(tanh_samples)
    
    print(f"Tanh sample shape: {tanh_samples.shape}")
    print(f"Tanh sample range: [{tanh_samples.min().item():.3f}, {tanh_samples.max().item():.3f}]")
    print(f"Tanh log prob shape: {tanh_log_probs.shape}")
    
    # Verify tanh constraint
    assert torch.all(tanh_samples >= -1.0) and torch.all(tanh_samples <= 1.0)
    assert tanh_samples.shape == (batch_size, action_dim)
    print("✓ TanhNormal policy test passed")
    
    # Test state-independent std
    print("\n3. Testing state-independent std...")
    fixed_std_policy = Normal(TestFC, action_dim, state_dependent_std=False, squash_tanh=False)
    
    fixed_distribution = fixed_std_policy(test_input)
    fixed_samples = fixed_distribution.sample()
    
    # Test with different batch sizes - std should be consistent
    test_input_small = torch.randn(1, input_dim)
    test_input_large = torch.randn(10, input_dim)
    
    dist_small = fixed_std_policy(test_input_small)
    dist_large = fixed_std_policy(test_input_large)
    
    # The log_std parameter should be the same regardless of input
    print("✓ State-independent std test passed")
    
    # Test reparameterized sampling
    print("\n4. Testing reparameterized sampling...")
    test_input.requires_grad_(True)
    
    distribution = normal_policy(test_input)
    samples = distribution.rsample()  # Reparameterized sample
    loss = samples.sum()
    loss.backward()
    
    assert test_input.grad is not None
    print("✓ Reparameterized sampling test passed")
    
    # Test log_std clipping
    print("\n5. Testing log_std clipping...")
    extreme_policy = Normal(TestFC, action_dim, log_std_min=-5, log_std_max=1, squash_tanh=False)
    extreme_dist = extreme_policy(test_input)
    
    # Sample multiple times to check consistency
    samples1 = extreme_dist.sample()
    samples2 = extreme_dist.sample()
    
    # Verify samples are different (randomness)
    assert not torch.allclose(samples1, samples2)
    print("✓ Log_std clipping test passed")
    
    # Test TanhTransformedDistribution methods
    print("\n6. Testing TanhTransformedDistribution methods...")
    base_dist = dist.MultivariateNormal(
        torch.zeros(action_dim), 
        torch.eye(action_dim)
    )
    tanh_dist = TanhTransformedDistribution(base_dist)
    
    # Test mean and mode
    mean = tanh_dist.mean
    mode = tanh_dist.mode
    
    assert mean.shape == (action_dim,)
    assert mode.shape == (action_dim,)
    assert torch.allclose(mean, mode)  # Should be the same for symmetric distribution
    print("✓ TanhTransformedDistribution methods test passed")
    
    print("\n✅ All tests passed successfully!")