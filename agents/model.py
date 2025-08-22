from typing import Callable, Optional, Sequence, Any, Type
import functools
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as dist
import numpy as np
import math
from functools import partial


def default_init(scale: Optional[float] = 1.0):
    """Default initialization function that mimics the original behavior."""
    def _init(tensor):
        nn.init.xavier_uniform_(tensor, gain=scale)
    return _init

def orthogonal_init(scale: Optional[float] = math.sqrt(2.0), *args, **kwargs):
    """Orthogonal initialization with optional scaling."""
    def _init(tensor):
        nn.init.orthogonal_(tensor, gain=scale)
    return _init

def pytorch_init(scale: Optional[float] = 1.0, fan_in=None):
    """Default init for PyTorch Linear layer weights and biases."""
    def _init(tensor):
        if fan_in is None:
            fan_in = tensor.shape[-2] if len(tensor.shape) > 1 else tensor.shape[0]
        bound = math.sqrt(1 / fan_in) * scale
        nn.init.uniform_(tensor, -bound, bound)
    return _init

def uniform_init(bound: Optional[float] = 1.0, *args, **kwargs):
    """Uniform initialization within bounds."""
    def _init(tensor):
        nn.init.uniform_(tensor, -bound, bound)
    return _init

def zeros_init(scale: Optional[float] = 1.0, *args, **kwargs):
    """Zero initialization."""
    def _init(tensor):
        nn.init.zeros_(tensor)
    return _init

def constant_init(scale, *args, **kwargs):
    """Constant initialization."""
    def _init(tensor):
        nn.init.constant_(tensor, scale)
    return _init

INIT_FNS = {
    None: default_init,
    "orthogonal": orthogonal_init,
    "pytorch": pytorch_init,
    "uniform": uniform_init,
}

BIAS_INIT_FNS = {
    None: zeros_init,
    "constant": constant_init,
    "pytorch": pytorch_init,
    "uniform": uniform_init,
}


def update_target_network(main_params, target_params, tau):
    """Update target network parameters using exponential moving average."""
    with torch.no_grad():
        for main_param, target_param in zip(main_params, target_params):
            target_param.data.copy_(
                tau * main_param.data + (1.0 - tau) * target_param.data
            )


def value_and_multi_grad(fun, n_outputs, argnums=0):
    """Compute value and gradients for multiple outputs."""
    def multi_grad_fn(*args, **kwargs):
        # Enable gradient computation
        for i, arg in enumerate(args):
            if i == argnums and isinstance(arg, torch.Tensor):
                arg.requires_grad_(True)
        
        outputs = fun(*args, **kwargs)
        if isinstance(outputs, tuple):
            values, *aux = outputs
        else:
            values = outputs
            aux = []
        
        # Compute gradients for each output
        grads = []
        for i in range(n_outputs):
            if isinstance(values, (list, tuple)):
                value = values[i]
            else:
                value = values[i] if len(values.shape) > 0 else values
            
            grad = torch.autograd.grad(
                value.sum(), args[argnums], 
                retain_graph=True, create_graph=True
            )[0]
            grads.append(grad)
        
        return (tuple(values) if isinstance(values, (list, tuple)) else values, *aux), tuple(grads)
    
    return multi_grad_fn


def broadcast_concatenate(*arrs):
    """Broadcast and concatenate tensors along the last dimension."""
    # Convert to tensors if needed
    tensors = [torch.as_tensor(arr) for arr in arrs]
    
    # Get broadcast shape (excluding last dimension)
    shapes = [t.shape[:-1] for t in tensors]
    broadcast_shape = torch.broadcast_shapes(*shapes)
    
    # Broadcast each tensor and concatenate
    broadcasted = []
    for t in tensors:
        new_shape = broadcast_shape + (t.shape[-1],)
        broadcasted.append(t.expand(new_shape))
    
    return torch.cat(broadcasted, dim=-1)


class MLPResNetBlock(nn.Module):
    """MLPResNet block."""
    
    def __init__(self, features: int, act: Callable = F.relu, 
                 dropout_rate: float = None, use_layer_norm: bool = False):
        super().__init__()
        self.features = features
        self.act = act
        self.dropout_rate = dropout_rate
        self.use_layer_norm = use_layer_norm
        
        # Build layers
        self.dense1 = nn.Linear(features, features * 4)
        self.dense2 = nn.Linear(features * 4, features)
        
        if use_layer_norm:
            self.layer_norm = nn.LayerNorm(features)
        
        if dropout_rate is not None and dropout_rate > 0.0:
            self.dropout = nn.Dropout(dropout_rate)
        
        # Initialize weights
        nn.init.xavier_uniform_(self.dense1.weight)
        nn.init.xavier_uniform_(self.dense2.weight)
    
    def forward(self, x, training: bool = False):
        residual = x
        
        if self.dropout_rate is not None and self.dropout_rate > 0.0:
            if training:
                x = self.dropout(x)
        
        if self.use_layer_norm:
            x = self.layer_norm(x)
        
        x = self.dense1(x)
        x = self.act(x)
        x = self.dense2(x)
        
        if residual.shape != x.shape:
            # Add projection layer for residual connection
            if not hasattr(self, 'projection'):
                self.projection = nn.Linear(residual.shape[-1], self.features)
                nn.init.xavier_uniform_(self.projection.weight)
            residual = self.projection(residual)
        
        return residual + x


class MLPResNet(nn.Module):
    """MLPResNet implementation."""
    
    def __init__(self, num_blocks: int, out_dim: int, dropout_rate: float = None,
                 use_layer_norm: bool = False, hidden_dim: int = 256,
                 activations: Callable = F.relu, kernel_init_type: Optional[str] = None):
        super().__init__()
        self.num_blocks = num_blocks
        self.out_dim = out_dim
        self.dropout_rate = dropout_rate
        self.use_layer_norm = use_layer_norm
        self.hidden_dim = hidden_dim
        self.activations = activations
        self.kernel_init_type = kernel_init_type
        
        # Build network - input layer will be created in forward pass
        self._built = False
        
    def _build_network(self, input_dim):
        """Build network layers when input dimension is known."""
        init_fn = INIT_FNS[self.kernel_init_type]()
        
        # Input layer
        self.input_dense = nn.Linear(input_dim, self.hidden_dim)
        init_fn(self.input_dense.weight)
        
        # ResNet blocks
        self.blocks = nn.ModuleList([
            MLPResNetBlock(
                self.hidden_dim, 
                act=self.activations,
                use_layer_norm=self.use_layer_norm,
                dropout_rate=self.dropout_rate
            ) for _ in range(self.num_blocks)
        ])
        
        # Output layer
        self.output_dense = nn.Linear(self.hidden_dim, self.out_dim)
        init_fn(self.output_dense.weight)
        
        self._built = True
    
    def forward(self, x: torch.Tensor, training: bool = False) -> torch.Tensor:
        if not self._built:
            self._build_network(x.shape[-1])
        
        x = self.input_dense(x)
        
        for block in self.blocks:
            x = block(x, training=training)
        
        x = self.activations(x)
        x = self.output_dense(x)
        
        return x


class Ensemble(nn.Module):
    """Ensemble of neural networks that can be evaluated in parallel."""
    
    def __init__(self, net_cls: Type[nn.Module], num: int = 2, **kwargs):
        super().__init__()
        self.net_cls = net_cls
        self.num = num
        
        # Create ensemble of networks
        self.networks = nn.ModuleList([
            self.net_cls(**kwargs) for _ in range(self.num)
        ])
    
    def forward(self, *args, **kwargs):
        """Forward pass through all networks in the ensemble."""
        outputs = []
        for network in self.networks:
            output = network(*args, **kwargs)
            outputs.append(output)
        
        return torch.stack(outputs, dim=0)


class MLP(nn.Module):
    """Multi-layer perceptron implementation."""
    
    def __init__(
        self,
        hidden_dims: Sequence[int],
        activations: Callable[[torch.Tensor], torch.Tensor] = F.relu,
        activate_final: bool = False,
        use_layer_norm: bool = False,
        scale_final: Optional[float] = None,
        dropout_rate: Optional[float] = None,
        use_pnorm: bool = False
    ):
        super().__init__()
        self.hidden_dims = hidden_dims
        self.activations = activations
        self.activate_final = activate_final
        self.use_layer_norm = use_layer_norm
        self.scale_final = scale_final
        self.dropout_rate = dropout_rate
        self.use_pnorm = use_pnorm
        
        # Build layers
        self.layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList() if use_layer_norm else None
        self.dropouts = nn.ModuleList() if dropout_rate is not None and dropout_rate > 0 else None
        
        self._built = False
        
    def _build_layers(self, input_dim: int):
        """Build layers when input dimension is known."""
        prev_dim = input_dim
        
        for i, size in enumerate(self.hidden_dims):
            layer = nn.Linear(prev_dim, size)
            
            # Apply Xavier uniform initialization
            if i + 1 == len(self.hidden_dims) and self.scale_final is not None:
                nn.init.xavier_uniform_(layer.weight, gain=self.scale_final)
            else:
                nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
            
            self.layers.append(layer)
            
            if self.use_layer_norm:
                self.layer_norms.append(nn.LayerNorm(size))
            
            if self.dropout_rate is not None and self.dropout_rate > 0:
                self.dropouts.append(nn.Dropout(self.dropout_rate))
            
            prev_dim = size
        
        self._built = True

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        if not self._built:
            self._build_layers(x.shape[-1])
        
        # Set training mode
        self.train(training)
        
        for i, layer in enumerate(self.layers):
            x = layer(x)
            
            if i + 1 < len(self.hidden_dims) or self.activate_final:
                if self.dropouts is not None:
                    x = self.dropouts[i](x)
                
                if self.layer_norms is not None:
                    x = self.layer_norms[i](x)
                
                x = self.activations(x)
        
        if self.use_pnorm:
            norm = torch.norm(x, dim=-1, keepdim=True).clamp(min=1e-10)
            x = x / norm
            
        return x


class TanhTransformedDistribution:
    """Tanh transformed distribution implementation."""
    
    def __init__(self, base_distribution):
        self.base_distribution = base_distribution
        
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
        value = torch.clamp(value, -0.999999, 0.999999)
        atanh_value = 0.5 * torch.log((1 + value) / (1 - value))
        
        base_log_prob = self.base_distribution.log_prob(atanh_value)
        log_jacobian = torch.log(1 - value.pow(2) + 1e-6)
        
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
    
    def __init__(self, base_cls: Type[nn.Module], action_dim: int,
                 log_std_min: Optional[float] = -20,
                 log_std_max: Optional[float] = 2,
                 state_dependent_std: bool = True,
                 squash_tanh: bool = False, **base_kwargs):
        super().__init__()
        self.action_dim = action_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.state_dependent_std = state_dependent_std
        self.squash_tanh = squash_tanh
        
        # Initialize base network
        self.base_network = base_cls(**base_kwargs)
        self._built = False
        
        if not self.state_dependent_std:
            self.output_log_std = nn.Parameter(torch.zeros(self.action_dim))
    
    def _build_output_layers(self, base_output_dim):
        """Build output layers when base network output dimension is known."""
        self.output_dense_mean = nn.Linear(base_output_dim, self.action_dim)
        
        if self.state_dependent_std:
            self.output_dense_log_std = nn.Linear(base_output_dim, self.action_dim)
        
        # Apply default initialization
        nn.init.xavier_uniform_(self.output_dense_mean.weight)
        nn.init.zeros_(self.output_dense_mean.bias)
        
        if self.state_dependent_std:
            nn.init.xavier_uniform_(self.output_dense_log_std.weight)
            nn.init.zeros_(self.output_dense_log_std.bias)
        
        self._built = True
    
    def forward(self, inputs: torch.Tensor, *args, **kwargs):
        """Forward pass through the network."""
        x = self.base_network(inputs, *args, **kwargs)
        
        if not self._built:
            self._build_output_layers(x.shape[-1])
        
        means = self.output_dense_mean(x)
        
        if self.state_dependent_std:
            log_stds = self.output_dense_log_std(x)
        else:
            log_stds = self.output_log_std.expand(means.shape[0], -1)
        
        log_stds = torch.clamp(log_stds, self.log_std_min, self.log_std_max)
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


class TruncatedNormal:
    """Truncated normal distribution."""
    
    def __init__(self, loc, scale, low, high):
        self.loc = loc
        self.scale = scale
        self.low = low
        self.high = high
        
    def sample(self, sample_shape=torch.Size()):
        """Sample from truncated normal distribution."""
        # Generate samples with correct shape
        if sample_shape == torch.Size():
            target_shape = self.loc.shape
        else:
            target_shape = sample_shape + self.loc.shape
        
        # Generate normal samples and clip them
        noise = torch.randn(target_shape, device=self.loc.device, dtype=self.loc.dtype)
        samples = self.loc + self.scale * noise
        return torch.clamp(samples, self.low, self.high)
    
    def rsample(self, sample_shape=torch.Size()):
        """Reparameterized sample (same as sample for this implementation)."""
        return self.sample(sample_shape)


class TD3Actor(nn.Module):
    """TD3 Actor - deterministic policy with noise."""
    
    def __init__(self, base_cls: Type[nn.Module], action_dim: int,
                 kernel_init_scale: float = 1.0, kernel_init_type: Optional[str] = None,
                 bias_init_scale: float = 0.0, bias_init_type: Optional[str] = None,
                 noise_scale: float = 0.2, noise_clip: float = 0.5, **base_kwargs):
        super().__init__()
        self.action_dim = action_dim
        self.kernel_init_scale = kernel_init_scale
        self.kernel_init_type = kernel_init_type
        self.bias_init_scale = bias_init_scale
        self.bias_init_type = bias_init_type
        self.noise_scale = noise_scale
        self.noise_clip = noise_clip
        
        self.base_network = base_cls(**base_kwargs)
        self._built = False
    
    def _build_output_layer(self, input_dim):
        """Build output layer when input dimension is known."""
        init_fn = INIT_FNS[self.kernel_init_type](self.kernel_init_scale)
        bias_init_fn = BIAS_INIT_FNS[self.bias_init_type](self.bias_init_scale)
        
        self.output_dense = nn.Linear(input_dim, self.action_dim)
        init_fn(self.output_dense.weight)
        bias_init_fn(self.output_dense.bias)
        
        self._built = True
    
    def forward(self, inputs, *args, **kwargs) -> TruncatedNormal:
        """Forward pass through TD3 actor."""
        x = self.base_network(inputs, *args, **kwargs)
        
        if not self._built:
            self._build_output_layer(x.shape[-1])
        
        output = self.output_dense(x)
        action = torch.tanh(output)
        
        distribution = TruncatedNormal(
            action, 
            self.noise_scale,
            low=action - self.noise_clip, 
            high=action + self.noise_clip
        )
        return distribution


if __name__ == "__main__":
    # Test cases
    print("Testing neural network implementations...")
    
    # Test MLP
    print("\n1. Testing MLP:")
    mlp = MLP(hidden_dims=[64, 32, 16])
    x = torch.randn(10, 20)
    output = mlp(x)
    print(f"MLP input shape: {x.shape}, output shape: {output.shape}")
    
    # Test MLPResNet
    print("\n2. Testing MLPResNet:")
    resnet = MLPResNet(num_blocks=2, out_dim=10, hidden_dim=64)
    output = resnet(x)
    print(f"MLPResNet input shape: {x.shape}, output shape: {output.shape}")
    
    # Test Ensemble
    print("\n3. Testing Ensemble:")
    ensemble = Ensemble(lambda: MLP(hidden_dims=[32, 16]), num=3)
    output = ensemble(x)
    print(f"Ensemble input shape: {x.shape}, output shape: {output.shape}")
    
    # Test Normal distribution
    print("\n4. Testing Normal distribution:")
    normal_policy = Normal(lambda: MLP(hidden_dims=[64, 32]), action_dim=5)
    distribution = normal_policy(x)
    sample = distribution.sample()
    print(f"Normal policy sample shape: {sample.shape}")
    print(f"Log prob shape: {distribution.log_prob(sample).shape}")
    
    # Test TanhNormal distribution
    print("\n5. Testing TanhNormal distribution:")
    tanh_normal_policy = TanhNormal(lambda: MLP(hidden_dims=[64, 32]), action_dim=5)
    tanh_distribution = tanh_normal_policy(x)
    tanh_sample = tanh_distribution.sample()
    print(f"TanhNormal policy sample shape: {tanh_sample.shape}")
    print(f"Sample range: [{tanh_sample.min().item():.3f}, {tanh_sample.max().item():.3f}]")
    
    # Test TD3Actor
    print("\n6. Testing TD3Actor:")
    td3_actor = TD3Actor(lambda: MLP(hidden_dims=[64, 32]), action_dim=5)
    td3_distribution = td3_actor(x)
    td3_sample = td3_distribution.sample()
    print(f"TD3Actor sample shape: {td3_sample.shape}")
    print(f"Sample range: [{td3_sample.min().item():.3f}, {td3_sample.max().item():.3f}]")
    
    # Test utility functions
    print("\n7. Testing utility functions:")
    
    # Test broadcast_concatenate
    a = torch.randn(5, 3, 2)
    b = torch.randn(5, 1, 4)
    concat_result = broadcast_concatenate(a, b)
    print(f"Broadcast concatenate: {a.shape} + {b.shape} = {concat_result.shape}")
    
    # Test update_target_network
    main_net = MLP(hidden_dims=[32, 16])
    target_net = MLP(hidden_dims=[32, 16])
    
    # Initialize target with same structure
    dummy_input = torch.randn(1, 10)
    main_net(dummy_input)
    target_net(dummy_input)
    
    # Test parameter update
    update_target_network(main_net.parameters(), target_net.parameters(), tau=0.1)
    print("Target network update completed successfully")
    
    print("\nAll tests passed successfully!")