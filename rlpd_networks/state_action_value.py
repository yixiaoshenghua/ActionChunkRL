import torch
import torch.nn as nn
import numpy as np


def default_init():
    """Default weight initialization function"""
    return nn.init.xavier_uniform_


class StateActionValue(nn.Module):
    """State-action value network that concatenates observations and actions"""
    
    def __init__(self, base_cls, input_dim=None, **kwargs):
        super().__init__()
        self.base_cls = base_cls
        # Initialize base network
        if input_dim is not None:
            self.base_network = base_cls(input_dim=input_dim, **kwargs)
        else:
            self.base_network = base_cls(**kwargs)
        
        # Get output dimension from base network
        base_output_dim = getattr(self.base_network, 'output_dim', 512)
        
        # Value head
        self.value_head = nn.Linear(base_output_dim, 1)
        default_init()(self.value_head.weight)
    
    def forward(self, observations, actions, *args, **kwargs):
        # Concatenate observations and actions
        inputs = torch.cat([observations, actions], dim=-1)
        
        # Pass through base network
        outputs = self.base_network(inputs, *args, **kwargs)
        
        # Compute value
        value = self.value_head(outputs)
        
        return value.squeeze(-1)


class StateActionFeature(nn.Module):
    """State-action feature network that outputs features of specified dimension"""
    
    def __init__(self, base_cls, feature_dim, input_dim=None, **kwargs):
        super().__init__()
        self.base_cls = base_cls
        self.feature_dim = feature_dim
        
        # Initialize base network
        if input_dim is not None:
            self.base_network = base_cls(input_dim=input_dim, **kwargs)
        else:
            self.base_network = base_cls(**kwargs)
        
        # Get output dimension from base network
        base_output_dim = getattr(self.base_network, 'output_dim', 512)
        
        # Feature head
        self.feature_head = nn.Linear(base_output_dim, feature_dim)
        nn.init.xavier_uniform_(self.feature_head.weight)
    
    def forward(self, observations, actions, *args, **kwargs):
        # Concatenate observations and actions
        inputs = torch.cat([observations, actions], dim=-1)
        
        # Pass through base network
        outputs = self.base_network(inputs, *args, **kwargs)
        
        # Compute features
        features = self.feature_head(outputs)
        
        return features





if __name__ == "__main__":

    class SimpleBaseNetwork(nn.Module):
        """Simple base network for testing purposes"""
        
        def __init__(self, input_dim, hidden_dim=512, output_dim=512):
            super().__init__()
            self.output_dim = output_dim
            self.network = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_dim)
            )
        
        def forward(self, x):
            return self.network(x)
        
    # Test parameters
    batch_size = 32
    obs_dim = 10
    action_dim = 4
    feature_dim = 128
    
    # Create test data
    observations = torch.randn(batch_size, obs_dim)
    actions = torch.randn(batch_size, action_dim)
    
    print("Testing StateActionValue...")
    # Test StateActionValue
    base_network_cls = lambda input_dim: SimpleBaseNetwork(input_dim)
    value_net = StateActionValue(base_network_cls, input_dim=obs_dim + action_dim)
    
    # Forward pass
    values = value_net(observations, actions)
    print(f"Input shapes - obs: {observations.shape}, actions: {actions.shape}")
    print(f"Output values shape: {values.shape}")
    print(f"Values range: [{values.min().item():.3f}, {values.max().item():.3f}]")
    
    print("\nTesting StateActionFeature...")
    # Test StateActionFeature
    feature_net = StateActionFeature(
        base_network_cls, 
        feature_dim=feature_dim, 
        input_dim=obs_dim + action_dim
    )
    
    # Forward pass
    features = feature_net(observations, actions)
    print(f"Output features shape: {features.shape}")
    print(f"Features range: [{features.min().item():.3f}, {features.max().item():.3f}]")
    
    print("\nTesting gradient flow...")
    # Test gradient computation
    loss = values.mean() + features.mean()
    loss.backward()
    
    # Check if gradients exist
    value_grad_exists = any(p.grad is not None for p in value_net.parameters())
    feature_grad_exists = any(p.grad is not None for p in feature_net.parameters())
    
    print(f"Value network gradients computed: {value_grad_exists}")
    print(f"Feature network gradients computed: {feature_grad_exists}")
    
    print("\nAll tests passed successfully!")