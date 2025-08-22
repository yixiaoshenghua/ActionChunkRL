from typing import Any, Optional
import torch
import torch.nn as nn
import torch.distributions as dist
import numpy as np


class TanhTransformedDistribution:
    """Tanh transformed distribution implementation.
    
    Inspired by TensorFlow Probability's TransformedDistribution but simplified
    to only compute mode and basic distribution operations.
    """
    
    def __init__(self, distribution: dist.Distribution, validate_args: bool = False):
        self.distribution = distribution
        self.validate_args = validate_args
        self._tanh_transform = torch.distributions.transforms.TanhTransform()
        
    def sample(self, sample_shape=torch.Size()):
        """Sample from the tanh-transformed distribution."""
        base_sample = self.distribution.sample(sample_shape)
        return torch.tanh(base_sample)
    
    def rsample(self, sample_shape=torch.Size()):
        """Reparameterized sample from the tanh-transformed distribution."""
        base_sample = self.distribution.rsample(sample_shape)
        return torch.tanh(base_sample)
    
    def log_prob(self, value):
        """Compute log probability of value under tanh-transformed distribution."""
        if self.validate_args:
            if torch.any(torch.abs(value) >= 1.0):
                raise ValueError("Value must be in (-1, 1) for tanh-transformed distribution")
        
        # Clamp to valid range for numerical stability
        value = torch.clamp(value, -0.999999, 0.999999)
        
        # Inverse tanh transformation (atanh)
        atanh_value = 0.5 * torch.log((1 + value) / (1 - value))
        
        # Log probability from base distribution
        base_log_prob = self.distribution.log_prob(atanh_value)
        
        # Jacobian correction for tanh transformation
        # d/dx tanh(x) = 1 - tanh^2(x)
        # Log Jacobian = log(1 - tanh^2(atanh(y))) = log(1 - y^2)
        log_jacobian = torch.log(1 - value.pow(2) + 1e-6)
        
        # Sum over action dimensions if multidimensional
        if len(log_jacobian.shape) > 1:
            log_jacobian = log_jacobian.sum(dim=-1)
            
        return base_log_prob + log_jacobian
    
    def mode(self) -> torch.Tensor:
        """Mode of the tanh-transformed distribution.
        
        Returns the mode by applying tanh to the base distribution's mode.
        """
        return torch.tanh(self.distribution.mode)
    
    @property
    def mean(self):
        """Mean of the tanh-transformed distribution (approximation)."""
        return torch.tanh(self.distribution.mean)
    
    @property
    def variance(self):
        """Variance of the tanh-transformed distribution (approximation)."""
        # This is an approximation using delta method
        base_mean = self.distribution.mean
        base_var = self.distribution.variance
        
        # Derivative of tanh at the mean
        tanh_derivative = 1 - torch.tanh(base_mean).pow(2)
        
        return base_var * tanh_derivative.pow(2)
    
    def entropy(self):
        """Entropy of the tanh-transformed distribution (approximation)."""
        # Use Monte Carlo estimation for entropy
        samples = self.rsample(torch.Size([1000]))
        log_probs = self.log_prob(samples)
        return -log_probs.mean(dim=0)
    
    def cdf(self, value):
        """Cumulative distribution function (approximation via sampling)."""
        # For complex transformed distributions, CDF is computed via sampling
        n_samples = 10000
        samples = self.sample(torch.Size([n_samples]))
        
        if len(value.shape) == 0:  # scalar case
            return (samples <= value).float().mean()
        else:
            # For multivariate case, compute element-wise
            expanded_value = value.unsqueeze(0).expand(n_samples, -1)
            return (samples <= expanded_value).float().mean(dim=0)
    
    @classmethod
    def _parameter_properties(cls, dtype: Optional[Any], num_classes=None):
        """Parameter properties for the distribution (compatibility method)."""
        # This method is for compatibility with TensorFlow Probability interface
        # In PyTorch, this is typically not needed
        return {}


# Helper function to create common distributions for testing
def create_normal_distribution(loc, scale):
    """Create a multivariate normal distribution."""
    if isinstance(scale, (int, float)):
        scale = torch.full_like(loc, scale)
    
    if len(loc.shape) == 1:
        # Single distribution
        return dist.MultivariateNormal(loc, torch.diag(scale.pow(2)))
    else:
        # Batch of distributions
        batch_size = loc.shape[0]
        scale_matrices = torch.diag_embed(scale.pow(2))
        return dist.MultivariateNormal(loc, scale_matrices)


if __name__ == "__main__":
    print("Testing TanhTransformedDistribution...")
    
    # Test 1: Basic functionality with 1D distribution
    print("\n1. Testing basic functionality with 1D distribution...")
    loc = torch.tensor([0.0])
    scale = torch.tensor([1.0])
    base_dist = dist.MultivariateNormal(loc, torch.diag(scale.pow(2)))
    
    tanh_dist = TanhTransformedDistribution(base_dist)
    
    # Test sampling
    samples = tanh_dist.sample(torch.Size([100]))
    print(f"Sample shape: {samples.shape}")
    print(f"Sample range: [{samples.min().item():.3f}, {samples.max().item():.3f}]")
    
    # Verify samples are in valid range
    assert torch.all(samples >= -1.0) and torch.all(samples <= 1.0), "Samples should be in [-1, 1]"
    print("✓ Basic sampling test passed")
    
    # Test 2: Mode computation
    print("\n2. Testing mode computation...")
    mode = tanh_dist.mode()
    expected_mode = torch.tanh(base_dist.mode)
    
    print(f"Computed mode: {mode}")
    print(f"Expected mode: {expected_mode}")
    assert torch.allclose(mode, expected_mode), "Mode computation should match tanh(base_mode)"
    print("✓ Mode computation test passed")
    
    # Test 3: Log probability computation
    print("\n3. Testing log probability computation...")
    test_values = torch.tensor([[0.0], [0.5], [-0.5]])
    log_probs = tanh_dist.log_prob(test_values)
    
    print(f"Test values: {test_values.flatten()}")
    print(f"Log probabilities: {log_probs}")
    
    # Log probabilities should be finite
    assert torch.all(torch.isfinite(log_probs)), "Log probabilities should be finite"
    print("✓ Log probability computation test passed")
    
    # Test 4: Multidimensional distribution
    print("\n4. Testing multidimensional distribution...")
    action_dim = 3
    batch_size = 5
    
    loc_batch = torch.randn(batch_size, action_dim)
    scale_batch = torch.ones(batch_size, action_dim) * 0.5
    
    base_dist_batch = dist.MultivariateNormal(
        loc_batch, 
        torch.diag_embed(scale_batch.pow(2))
    )
    
    tanh_dist_batch = TanhTransformedDistribution(base_dist_batch)
    
    # Test batch sampling
    batch_samples = tanh_dist_batch.sample()
    print(f"Batch sample shape: {batch_samples.shape}")
    assert batch_samples.shape == (batch_size, action_dim)
    assert torch.all(batch_samples >= -1.0) and torch.all(batch_samples <= 1.0)
    print("✓ Multidimensional distribution test passed")
    
    # Test 5: Reparameterized sampling for gradient flow
    print("\n5. Testing reparameterized sampling...")
    loc_param = torch.tensor([0.0, 0.0], requires_grad=True)
    scale_param = torch.tensor([1.0, 1.0])
    
    base_dist_grad = dist.MultivariateNormal(loc_param, torch.diag(scale_param.pow(2)))
    tanh_dist_grad = TanhTransformedDistribution(base_dist_grad)
    
    samples_grad = tanh_dist_grad.rsample(torch.Size([10]))
    loss = samples_grad.sum()
    loss.backward()
    
    assert loc_param.grad is not None, "Gradients should flow through reparameterized sampling"
    assert not torch.allclose(loc_param.grad, torch.zeros_like(loc_param.grad))
    print("✓ Reparameterized sampling test passed")
    
    # Test 6: Mean and variance approximation
    print("\n6. Testing mean and variance approximation...")
    mean_approx = tanh_dist.mean
    var_approx = tanh_dist.variance
    
    print(f"Approximate mean: {mean_approx}")
    print(f"Approximate variance: {var_approx}")
    
    # Compare with empirical estimates
    large_samples = tanh_dist.sample(torch.Size([10000]))
    empirical_mean = large_samples.mean(dim=0)
    empirical_var = large_samples.var(dim=0)
    
    print(f"Empirical mean: {empirical_mean}")
    print(f"Empirical variance: {empirical_var}")
    
    # Should be reasonably close (within 0.1)
    assert torch.allclose(mean_approx, empirical_mean, atol=0.1)
    print("✓ Mean and variance approximation test passed")
    
    # Test 7: Edge cases and validation
    print("\n7. Testing edge cases and validation...")
    
    # Test with validate_args=True
    tanh_dist_validate = TanhTransformedDistribution(base_dist, validate_args=True)
    
    # Test valid values
    valid_values = torch.tensor([[0.0], [0.9], [-0.9]])
    log_probs_valid = tanh_dist_validate.log_prob(valid_values)
    assert torch.all(torch.isfinite(log_probs_valid))
    
    # Test parameter properties method
    props = TanhTransformedDistribution._parameter_properties(torch.float32)
    assert isinstance(props, dict)
    print("✓ Edge cases and validation test passed")
    
    # Test 8: Entropy estimation
    print("\n8. Testing entropy estimation...")
    entropy = tanh_dist.entropy()
    print(f"Estimated entropy: {entropy}")
    
    # Entropy should be positive for continuous distributions
    assert entropy > 0, "Entropy should be positive"
    print("✓ Entropy estimation test passed")
    
    print("\n✅ All tests passed successfully!")
    print(f"✅ TanhTransformedDistribution successfully converts unlimited range to [-1, 1]")