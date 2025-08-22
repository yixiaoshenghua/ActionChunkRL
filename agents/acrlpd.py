import copy
from typing import Any, Dict, Optional
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from functools import partial

from utils.flax_utils import ModuleDict, TrainState
from rlpd_networks.ensemble import Ensemble
from rlpd_networks.state_action_value import StateActionValue
from rlpd_networks.mlp import MLP
from rlpd_distributions.tanh_normal import TanhNormal


class Temperature(nn.Module):
    """Temperature parameter for SAC entropy regularization."""
    
    def __init__(self, initial_temperature: float = 1.0):
        super().__init__()
        self.log_temp = nn.Parameter(
            torch.log(torch.tensor(initial_temperature, dtype=torch.float32))
        )
    
    def forward(self) -> torch.Tensor:
        return torch.exp(self.log_temp)


class ACRLPDAgent:
    """Soft actor-critic (SAC) agent with action chunking.
    
    This agent can also be used for reinforcement learning with prior data (RLPD).
    """
    
    def __init__(self, network: TrainState, config: Dict[str, Any]):
        self.network = network
        self.config = config
        
    
    def critic_loss(self, batch: Dict[str, torch.Tensor], grad_params=None):
        """Compute the SAC critic loss."""
        
        if self.config["action_chunking"]:
            batch_actions = batch["actions"].reshape(batch["actions"].shape[0], -1)
        else:
            batch_actions = batch["actions"][..., 0, :]  # take the first action
        
        # Sample next actions from actor
        with torch.no_grad():
            next_dist = self.network(batch['next_observations'][..., -1, :], name='actor')
            next_actions = next_dist.sample()
            
            # Get target Q values
            next_qs = self.network(
                batch['next_observations'][..., -1, :], 
                next_actions, 
                name='target_critic'
            )
            
            if self.config['q_agg'] == 'min':
                next_q = torch.min(next_qs, dim=0)[0]
            else:
                next_q = torch.mean(next_qs, dim=0)
            
            target_q = (batch['rewards'][..., -1] + 
                       (self.config['discount'] ** self.config["horizon_length"]) * 
                       batch['masks'][..., -1] * next_q)
        
        # Current Q values
        q = self.network(batch['observations'], batch_actions, name='critic')
        
        # Critic loss with importance weighting
        critic_loss = (torch.square(q - target_q) * batch['valid'][..., -1]).mean()
        
        return critic_loss, {
            'critic_loss': critic_loss.item(),
            'q_mean': q.mean().item(),
            'q_max': q.max().item(),
            'q_min': q.min().item(),
        }
    
    def actor_loss(self, batch: Dict[str, torch.Tensor], grad_params=None):
        """Compute the SAC actor loss."""
        
        if self.config["action_chunking"]:
            batch_actions = batch["actions"].reshape(batch["actions"].shape[0], -1)
        else:
            batch_actions = batch["actions"][..., 0, :]  # take the first action
        
        # Sample actions from current policy
        dist = self.network(batch['observations'], name='actor')
        actions = dist.sample()
        log_probs = dist.log_prob(actions)
        
        # Actor loss
        qs = self.network(batch['observations'], actions, name='critic')
        q = torch.mean(qs, dim=0)
        
        alpha = self.network(name='alpha')
        actor_loss = (log_probs * alpha - q).mean()
        
        # Entropy loss
        entropy = -log_probs.mean()
        alpha_loss = (alpha * (entropy - self.config['target_entropy'])).mean()
        
        # BC loss
        bc_actions = torch.clamp(batch_actions, -1 + 1e-5, 1 - 1e-5)
        bc_loss = -dist.log_prob(bc_actions).mean() * self.config["bc_alpha"]
        
        total_loss = actor_loss + alpha_loss + bc_loss
        
        return total_loss, {
            'total_loss': total_loss.item(),
            'actor_loss': actor_loss.item(),
            'alpha_loss': alpha_loss.item(),
            'bc_loss': bc_loss.item(),
            'alpha': alpha.item(),
            'entropy': -log_probs.mean().item(),
            'q': q.mean().item(),
        }
    
    def total_loss(self, batch: Dict[str, torch.Tensor], grad_params=None):
        """Compute the total loss."""
        info = {}
        
        critic_loss, critic_info = self.critic_loss(batch, grad_params)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v
        
        actor_loss, actor_info = self.actor_loss(batch, grad_params)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v
        
        loss = critic_loss + actor_loss
        return loss, info
    
    def target_update(self):
        """Update the target network using soft update."""
        tau = self.config['tau']
        
        # Get current and target critic parameters
        critic_params = dict(self.network.model_def.modules_dict['critic'].named_parameters())
        target_critic_params = dict(self.network.model_def.modules_dict['target_critic'].named_parameters())
        
        # Soft update
        with torch.no_grad():
            for name, param in critic_params.items():
                if name in target_critic_params:
                    target_param = target_critic_params[name]
                    target_param.data.copy_(
                        tau * param.data + (1 - tau) * target_param.data
                    )
    
    def update(self, batch: Dict[str, torch.Tensor]):
        """Update the agent and return information dictionary."""
        
        def loss_fn(params):
            return self.total_loss(batch, params)
        
        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update()
        
        # Update network
        self.network = new_network
        
        return self, info
    
    def batch_update(self, batch_data):
        """Update the agent with a batch of data."""
        total_info = {}
        
        for batch in batch_data:
            agent, info = self.update(batch)
            
            # Accumulate info
            for key, value in info.items():
                if key not in total_info:
                    total_info[key] = []
                total_info[key].append(value)
        
        # Average the info
        avg_info = {k: np.mean(v) for k, v in total_info.items()}
        
        return agent, avg_info
    
    def sample_actions(self, observations: torch.Tensor):
        """Sample actions from the actor."""
        with torch.no_grad():
            dist = self.network(observations, name='actor')
            actions = dist.sample()
            actions = torch.clamp(actions, -1, 1)
        return actions
    
    @classmethod
    def create(cls, seed: int, ex_observations: torch.Tensor, 
               ex_actions: torch.Tensor, config: Dict[str, Any], device: torch.device):
        """Create a new agent.
        
        Args:
            seed: Random seed.
            ex_observations: Example batch of observations.
            ex_actions: Example batch of actions.
            config: Configuration dictionary.
        """
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        action_dim = ex_actions.shape[-1]
        obs_dim = ex_observations.shape[-1]
        
        if config["action_chunking"]:
            full_actions = torch.cat([ex_actions] * config["horizon_length"], dim=-1)
        else:
            full_actions = ex_actions
        full_action_dim = full_actions.shape[-1]
        
        if config['target_entropy'] is None:
            config['target_entropy'] = -config['target_entropy_multiplier'] * full_action_dim
        
        # Define networks with proper input dimensions
        def create_critic_network():
            base_network = MLP(
                hidden_dims=list(config['value_hidden_dims']),
                activate_final=True,
                use_layer_norm=config["layer_norm"]
            )
            return StateActionValue(
                lambda: base_network,
                #input_dim=obs_dim + full_action_dim
            )
        
        def create_actor_network():
            base_network = MLP(
                hidden_dims=list(config["actor_hidden_dims"]),
                activate_final=True
            )
            return TanhNormal(
                lambda: base_network,
                input_dim=list(config["actor_hidden_dims"])[-1],
                action_dim=full_action_dim
            )
        
        # Create network instances
        critic_net = Ensemble(create_critic_network, num=config["num_qs"])
        target_critic_net = Ensemble(create_critic_network, num=config["num_qs"])
        actor_net = create_actor_network()
        alpha_net = Temperature(config["init_temp"])
        
        # Initialize networks with dummy data
        dummy_obs = torch.randn(1, obs_dim)
        dummy_actions = torch.randn(1, full_action_dim)
        
        with torch.no_grad():
            critic_net(dummy_obs, dummy_actions)
            target_critic_net(dummy_obs, dummy_actions)
            actor_net(dummy_obs)
            alpha_net()
        
        # Copy critic parameters to target critic
        target_critic_net.load_state_dict(critic_net.state_dict())
        
        # Create module dict
        networks = {
            'critic': critic_net,
            'target_critic': target_critic_net,
            'actor': actor_net,
            'alpha': alpha_net
        }
        
        network_def = ModuleDict(networks).to(device)
        
        # Create optimizer
        optimizer = optim.Adam(network_def.parameters(), lr=config['lr'])
        
        # Create train state
        network = TrainState.create(
            model_def=network_def,
            optimizer=optimizer
        )
        
        return cls(seed, network=network, config=config)


def get_config():
    """Get default configuration for ACRLPD agent."""
    config = {
        'agent_name': 'acrlpd',
        'lr': 3e-4,
        'batch_size': 256,
        'actor_hidden_dims': (512, 512, 512, 512),
        'value_hidden_dims': (512, 512, 512, 512),
        'layer_norm': True,
        'actor_layer_norm': False,
        'discount': 0.99,
        'tau': 0.005,
        'num_qs': 10,
        'target_entropy': None,  # Will be set automatically
        'target_entropy_multiplier': 0.5,
        'alpha': 1.0,
        'bc_alpha': 0.0,
        'q_agg': 'mean',
        'horizon_length': 4,  # Default value
        'action_chunking': True,
        'init_temp': 1.0,
    }
    return config


if __name__ == "__main__":
    # Test the implementation
    print("Testing ACRLPD Agent...")
    
    # Create test data
    batch_size = 32
    obs_dim = 17
    action_dim = 6
    horizon_length = 4
    
    config = get_config()
    config['horizon_length'] = horizon_length
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Example observations and actions
    ex_observations = torch.randn(batch_size, obs_dim).to(device)
    ex_actions = torch.randn(batch_size, action_dim).to(device)
    
    print(f"Creating agent with obs_dim={obs_dim}, action_dim={action_dim}")
    
    # Create agent
    agent = ACRLPDAgent.create(
        seed=42,
        ex_observations=ex_observations,
        ex_actions=ex_actions,
        config=config,
        device=device,
    )
    
    print("Agent created successfully!")
    
    # Test sampling actions
    test_obs = torch.randn(10, obs_dim).to(device)
    actions = agent.sample_actions(test_obs)
    print(f"Sampled actions shape: {actions.shape}")
    print(f"Action range: [{actions.min().item():.3f}, {actions.max().item():.3f}]")
    
    # Create test batch for training
    batch = {
        'observations': torch.randn(batch_size, obs_dim).to(device),
        'actions': torch.randn(batch_size, horizon_length, action_dim).to(device),
        'rewards': torch.randn(batch_size, horizon_length).to(device),
        'next_observations': torch.randn(batch_size, horizon_length, obs_dim).to(device),
        'masks': torch.ones(batch_size, horizon_length).to(device),
        'valid': torch.ones(batch_size, horizon_length).to(device)
    }
    
    print("Testing agent update...")
    
    # Test update
    agent, info = agent.update(batch)
    print("Update completed successfully!")
    print(f"Training info: {info}")
    
    # Test temperature parameter
    alpha_value = agent.network(name='alpha')
    print(f"Current alpha (temperature): {alpha_value.item():.4f}")
    
    print("All tests passed!")