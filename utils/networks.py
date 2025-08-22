import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Distribution, Normal, TransformedDistribution
from torch.distributions.transforms import TanhTransform
from torch.distributions.independent import Independent

from typing import Any, Optional, Sequence
import math

# --- Helper Functions & Modules ---

def default_init(scale: float = 1.0):
    """
    Returns a function that initializes the weights of a module.
    This function is designed to be used with `module.apply()`.
    """
    def _init_weights(m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5), mode='fan_in')
            m.weight.data *= scale
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return _init_weights


class Ensemble(nn.Module):
    """
    A wrapper to create an ensemble of PyTorch modules.
    This mimics the behavior of `flax.linen.vmap`.
    """
    def __init__(self, module_cls: type, num_ensembles: int, **kwargs):
        super().__init__()
        self.models = nn.ModuleList([module_cls(**kwargs) for _ in range(num_ensembles)])

    def forward(self, *args, **kwargs) -> torch.Tensor:
        """
        Forward pass through all models in the ensemble.
        """
        outputs = [model(*args, **kwargs) for model in self.models]
        return torch.stack(outputs, dim=0)


class FourierFeatures(nn.Module):
    """
    Fourier feature mapping for timestep embedding.
    """
    def __init__(self, output_size: int = 64, learnable: bool = False):
        super().__init__()
        self.output_size = output_size
        self.learnable = learnable
        
        if self.learnable:
            self.register_parameter(
                'kernel', 
                nn.Parameter(torch.randn(self.output_size // 2, 1) * 0.2)
            )
        else:
            half_dim = self.output_size // 2
            f = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
            f = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -f)
            self.register_buffer('frequencies', f)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(-1)
            
        if self.learnable:
            f = 2 * math.pi * x @ self.kernel.T
        else:
            f = x * self.frequencies
            
        return torch.cat([torch.cos(f), torch.sin(f)], dim=-1)


class Identity(nn.Module):
    """Identity layer."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class MLP(nn.Module):
    """
    PyTorch implementation of a Multi-Layer Perceptron using standard nn.Linear.
    """
    def __init__(self, 
                 input_dim: int,
                 hidden_dims: Sequence[int], 
                 activations: Any = nn.GELU, 
                 activate_final: bool = False, 
                 kernel_init_fn: Any = default_init(), 
                 layer_norm: bool = False):
        super().__init__()
        
        self.hidden_dims = hidden_dims
        self.activate_final = activate_final
        self.use_layer_norm = layer_norm
        self.intermediate_feature = None

        layers = []
        current_dim = input_dim
        for i, size in enumerate(hidden_dims):
            layer = nn.Linear(current_dim, size)
            layer.apply(kernel_init_fn)
            layers.append(layer)
            
            is_final_layer = (i + 1 == len(hidden_dims))
            if not is_final_layer or self.activate_final:
                if self.use_layer_norm:
                    layers.append(nn.LayerNorm(size))
                layers.append(activations())
            current_dim = size
        
        self.network = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dense_layer_count = 0
        for layer in self.network:
            x = layer(x)
            if isinstance(layer, nn.Linear):
                if dense_layer_count == len(self.hidden_dims) - 2:
                    self.intermediate_feature = x
                dense_layer_count += 1
        return x


class LogParam(nn.Module):
    """
    Scalar parameter module with log scale for positivity constraint.
    """
    def __init__(self, init_value: float = 1.0):
        super().__init__()
        self.log_value = nn.Parameter(torch.full((), math.log(init_value)))
        
    def forward(self) -> torch.Tensor:
        return torch.exp(self.log_value)


class TransformedWithMode(TransformedDistribution):
    """
    A TransformedDistribution that provides a `mode` method.
    """
    @property
    def mode(self) -> torch.Tensor:
        mode = self.base_dist.mode
        for transform in self.transforms:
            mode = transform(mode)
        return mode


class Actor(nn.Module):
    """
    PyTorch implementation of a Gaussian Actor network.
    """
    def __init__(self,
                 obs_dim: int,
                 action_dim: int,
                 hidden_dims: Sequence[int],
                 layer_norm: bool = False,
                 log_std_min: Optional[float] = -20.0,
                 log_std_max: Optional[float] = 2.0,
                 tanh_squash: bool = False,
                 state_dependent_std: bool = False,
                 const_std: bool = True,
                 final_fc_init_scale: float = 1e-2,
                 encoder: Optional[nn.Module] = None):
        super().__init__()
        
        self.action_dim = action_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.tanh_squash = tanh_squash
        self.state_dependent_std = state_dependent_std
        self.const_std = const_std
        self.encoder = encoder if encoder is not None else Identity()
        
        encoder_output_dim = obs_dim
        self.actor_net = MLP(
            input_dim=encoder_output_dim, 
            hidden_dims=hidden_dims, 
            activate_final=True, 
            layer_norm=layer_norm
        )
        
        last_hidden_dim = hidden_dims[-1]
        self.mean_net = nn.Linear(last_hidden_dim, action_dim)
        self.mean_net.apply(default_init(final_fc_init_scale))
        
        if self.state_dependent_std:
            self.log_std_net = nn.Linear(last_hidden_dim, action_dim)
            self.log_std_net.apply(default_init(final_fc_init_scale))
        elif not self.const_std:
            self.log_stds = nn.Parameter(torch.zeros(action_dim))

    def forward(self, observations: torch.Tensor, temperature: float = 1.0) -> Distribution:
        inputs = self.encoder(observations)
        features = self.actor_net(inputs)
        
        means = self.mean_net(features)
        
        if self.state_dependent_std:
            log_stds = self.log_std_net(features)
        elif self.const_std:
            log_stds = torch.zeros_like(means)
        else:
            log_stds = self.log_stds.expand_as(means)
            
        log_stds = torch.clamp(log_stds, self.log_std_min, self.log_std_max)
        stds = torch.exp(log_stds) * temperature
        
        base_dist = Independent(Normal(loc=means, scale=stds), reinterpreted_batch_ndims=1)
        
        if self.tanh_squash:
            return TransformedWithMode(base_dist, [TanhTransform(cache_size=1)])
        
        return base_dist


class Value(nn.Module):
    """
    PyTorch implementation of a Value/Critic network.
    """
    def __init__(self,
                 obs_dim: int,
                 hidden_dims: Sequence[int],
                 action_dim: int = 0,
                 layer_norm: bool = True,
                 num_ensembles: int = 2,
                 encoder: Optional[nn.Module] = None):
        super().__init__()
        
        self.encoder = encoder if encoder is not None else Identity()
        
        encoder_output_dim = obs_dim
        input_dim = encoder_output_dim + action_dim
        
        mlp_configs = {
            "input_dim": input_dim,
            "hidden_dims": (*hidden_dims, 1),
            "activate_final": False,
            "layer_norm": layer_norm
        }
        
        if num_ensembles > 1:
            self.value_net = Ensemble(MLP, num_ensembles, **mlp_configs)
        else:
            self.value_net = MLP(**mlp_configs)

    def forward(self, observations: torch.Tensor, actions: Optional[torch.Tensor] = None) -> torch.Tensor:
        encoded_obs = self.encoder(observations)
        
        inputs = [encoded_obs]
        if actions is not None:
            inputs.append(actions)
        
        concat_inputs = torch.cat(inputs, dim=-1)
        
        values = self.value_net(concat_inputs).squeeze(-1)
        return values


class ActorVectorField(nn.Module):
    """
    PyTorch implementation of an Actor vector field for flow matching.
    """
    def __init__(self,
                 obs_dim: int,
                 action_dim: int,
                 hidden_dims: Sequence[int],
                 layer_norm: bool = False,
                 encoder: Optional[nn.Module] = None,
                 use_fourier_features: bool = False,
                 fourier_feature_dim: int = 64):
        super().__init__()
        
        self.encoder = encoder if encoder is not None else Identity()
        self.use_fourier_features = use_fourier_features
        
        encoder_output_dim = obs_dim
        input_dim = encoder_output_dim + action_dim
        
        if self.use_fourier_features:
            self.ff = FourierFeatures(fourier_feature_dim)
            input_dim += fourier_feature_dim
            
        self.mlp = MLP(
            input_dim=input_dim, 
            hidden_dims=(*hidden_dims, action_dim), 
            activate_final=False, 
            layer_norm=layer_norm
        )
            
    def forward(self, observations: torch.Tensor, actions: torch.Tensor, times: Optional[torch.Tensor] = None, is_encoded: bool = False) -> torch.Tensor:
        if not is_encoded:
            observations = self.encoder(observations)
        
        inputs = [observations, actions]
        
        if self.use_fourier_features:
            if times is None:
                raise ValueError("`times` must be provided when `use_fourier_features` is True.")
            time_features = self.ff(times)
            inputs.append(time_features)
        
        concat_inputs = torch.cat(inputs, dim=-1)
        vectors = self.mlp(concat_inputs)
        return vectors


# --- Test Cases ---
if __name__ == '__main__':
    # --- Configuration ---
    BATCH_SIZE = 4
    STATE_DIM = 16
    ACTION_DIM = 6
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"--- Running PyTorch Model Tests on {DEVICE} ---\n")

    # --- Dummy Data ---
    dummy_obs = torch.randn(BATCH_SIZE, STATE_DIM, device=DEVICE)
    dummy_actions = torch.randn(BATCH_SIZE, ACTION_DIM, device=DEVICE)
    dummy_times = torch.rand(BATCH_SIZE, 1, device=DEVICE)

    # --- 1. Test Actor ---
    print("--- Testing Actor ---")
    actor = Actor(
        obs_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        hidden_dims=(256, 256),
        tanh_squash=True
    ).to(DEVICE)
    
    dist = actor(dummy_obs)
    
    print(f"Actor Model:\n{actor}\n")
    assert isinstance(dist, Distribution), "Actor output must be a Distribution"
    
    sample = dist.sample()
    mode = dist.mode
    
    print(f"Distribution type: {type(dist)}")
    print(f"Sample shape: {sample.shape}")
    print(f"Mode shape: {mode.shape}")
    assert sample.shape == (BATCH_SIZE, ACTION_DIM)
    assert mode.shape == (BATCH_SIZE, ACTION_DIM)
    print("Actor test successful!\n")

    # --- 2. Test Value (Critic) with Ensemble ---
    print("--- Testing Value (Critic) ---")
    NUM_ENSEMBLES = 2
    critic = Value(
        obs_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        hidden_dims=(256, 256),
        num_ensembles=NUM_ENSEMBLES
    ).to(DEVICE)

    q_values = critic(dummy_obs, dummy_actions)

    print(f"Critic Model:\n{critic}\n")
    print(f"Q-values shape: {q_values.shape}")
    assert q_values.shape == (NUM_ENSEMBLES, BATCH_SIZE)
    print("Critic test successful!\n")
    
    # Test single value function
    value_fn = Value(obs_dim=STATE_DIM, hidden_dims=(256, 256), num_ensembles=1).to(DEVICE)
    v_values = value_fn(dummy_obs)
    print(f"Single V-values shape: {v_values.shape}")
    assert v_values.shape == (BATCH_SIZE,)
    print("Single Value Function test successful!\n")

    # --- 3. Test ActorVectorField ---
    print("--- Testing ActorVectorField ---")
    vector_field = ActorVectorField(
        obs_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        hidden_dims=(256, 256),
        use_fourier_features=True,
        fourier_feature_dim=64
    ).to(DEVICE)

    vectors = vector_field(dummy_obs, dummy_actions, dummy_times)
    
    print(f"Vector Field Model:\n{vector_field}\n")
    print(f"Output vector shape: {vectors.shape}")
    assert vectors.shape == (BATCH_SIZE, ACTION_DIM)
    print("ActorVectorField test successful!\n")

    # --- 4. Test MLP intermediate feature capture ---
    print("--- Testing MLP `sow` equivalent ---")
    mlp = vector_field.mlp
    feature = mlp.intermediate_feature
    print(f"Captured intermediate feature shape: {feature.shape}")
    # The feature is from the output of the second-to-last dense layer
    assert feature is not None
    assert feature.shape == (BATCH_SIZE, mlp.hidden_dims[-2]) # Second to last hidden dim
    print("MLP intermediate feature capture successful!\n")
    
    print("--- All tests passed! ---")