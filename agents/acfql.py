import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Any, Dict, Optional

from utils.encoders import encoder_modules
from utils.flax_utils import ModuleDict, TrainState
from utils.networks import ActorVectorField, Value


class ACFQLAgent:
    """Flow Q-learning (FQL) agent with action chunking."""

    def __init__(self, network: TrainState, config: Dict[str, Any]):
        self.network = network
        self.config = config

    def critic_loss(self, batch: Dict[str, torch.Tensor], grad_params: Optional[Dict] = None):
        """Compute the FQL critic loss."""

        if self.config["action_chunking"]:
            batch_actions = batch["actions"].reshape(batch["actions"].shape[0], -1)
        else:
            batch_actions = batch["actions"][..., 0, :]  # take the first action
        
        # TD loss
        next_actions = self.sample_actions(batch['next_observations'][..., -1, :])

        next_qs = self.network.select('target_critic')(batch['next_observations'][..., -1, :], actions=next_actions)
        if self.config['q_agg'] == 'min':
            next_q = next_qs.min(dim=0)[0]
        else:
            next_q = next_qs.mean(dim=0)
        
        target_q = batch['rewards'][..., -1] + \
            (self.config['discount'] ** self.config["horizon_length"]) * batch['masks'][..., -1] * next_q

        q = self.network.select('critic')(batch['observations'], actions=batch_actions)
        
        critic_loss = ((q - target_q) ** 2 * batch['valid'][..., -1]).mean()

        return critic_loss, {
            'critic_loss': critic_loss.item(),
            'q_mean': q.mean().item(),
            'q_max': q.max().item(),
            'q_min': q.min().item(),
        }

    def actor_loss(self, batch: Dict[str, torch.Tensor], grad_params: Optional[Dict] = None):
        """Compute the FQL actor loss."""
            
        if self.config["action_chunking"]:
            batch_actions = batch["actions"].reshape(batch["actions"].shape[0], -1)
        else:
            batch_actions = batch["actions"][..., 0, :]
            
        batch_size, action_dim = batch_actions.shape

        # BC flow loss
        x_0 = torch.randn(batch_size, action_dim, device=batch_actions.device)
        x_1 = batch_actions
        t = torch.rand(batch_size, 1, device=batch_actions.device)
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        pred = self.network.select('actor_bc_flow')(batch['observations'], x_t, t)

        # Only bc on the valid chunk indices
        if self.config["action_chunking"]:
            pred_reshaped = pred.reshape(batch_size, self.config["horizon_length"], self.config["action_dim"])
            vel_reshaped = vel.reshape(batch_size, self.config["horizon_length"], self.config["action_dim"])
            bc_flow_loss = ((pred_reshaped - vel_reshaped) ** 2 * batch["valid"][..., None]).mean()
        else:
            bc_flow_loss = ((pred - vel) ** 2).mean()

        if self.config["actor_type"] == "distill-ddpg":
            # Distillation loss
            noises = torch.randn(batch_size, action_dim, device=batch_actions.device)
            target_flow_actions = self.compute_flow_actions(batch['observations'], noises=noises)
            actor_actions = self.network.select('actor_onestep_flow')(batch['observations'], noises)
            distill_loss = ((actor_actions - target_flow_actions) ** 2).mean()
            
            # Q loss
            actor_actions = torch.clamp(actor_actions, -1, 1)
            qs = self.network.select('critic')(batch['observations'], actions=actor_actions)
            q = qs.mean(dim=0)
            q_loss = -q.mean()
        else:
            distill_loss = torch.tensor(0.0)
            q_loss = torch.tensor(0.0)

        # Total loss
        actor_loss = bc_flow_loss + self.config['alpha'] * distill_loss + q_loss

        return actor_loss, {
            'actor_loss': actor_loss.item(),
            'bc_flow_loss': bc_flow_loss.item(),
            'distill_loss': distill_loss.item(),
        }

    def total_loss(self, batch: Dict[str, torch.Tensor], grad_params: Optional[Dict] = None):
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

    def target_update(self, network: TrainState):
        """Update the target network using soft update."""
        with torch.no_grad():
            # Get source and target critic modules
            source_critic = network.model_def.modules_dict['critic']
            target_critic = network.model_def.modules_dict['target_critic']
            
            # Soft update: target = tau * source + (1 - tau) * target
            for target_param, source_param in zip(target_critic.parameters(), source_critic.parameters()):
                target_param.data.copy_(
                    self.config['tau'] * source_param.data + 
                    (1 - self.config['tau']) * target_param.data
                )

    def update(self, batch: Dict[str, torch.Tensor]):
        """Update the agent and return a new agent with information dictionary."""
        def loss_fn(params):
            return self.total_loss(batch, params)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network)
        
        new_agent = ACFQLAgent(new_network, self.config)
        return new_agent, info

    def batch_update(self, batch: Dict[str, torch.Tensor]):
        """Update the agent with batch processing."""
        agent = self
        infos = []
        
        for i in range(batch["observations"].shape[0]):
            single_batch = {k: v[i:i+1] for k, v in batch.items()}
            agent, info = agent.update(single_batch)
            infos.append(info)
        
        # Average the info values
        avg_info = {}
        for key in infos[0].keys():
            avg_info[key] = np.mean([info[key] for info in infos])
            
        return agent, avg_info

    def sample_actions(self, observations: torch.Tensor):
        """Sample actions from the policy."""
            
        if self.config["actor_type"] == "distill-ddpg":
            action_dim = (self.config['action_dim'] * 
                         (self.config['horizon_length'] if self.config["action_chunking"] else 1))
            noises = torch.randn(*observations.shape[:-1], action_dim, device=observations.device)
            actions = self.network.select('actor_onestep_flow')(observations, noises)
            actions = torch.clamp(actions, -1, 1)

        elif self.config["actor_type"] == "best-of-n":
            action_dim = (self.config['action_dim'] * 
                         (self.config['horizon_length'] if self.config["action_chunking"] else 1))
            noises = torch.randn(
                *observations.shape[:-1], 
                self.config["actor_num_samples"], 
                action_dim,
                device=observations.device
            )
            observations_expanded = observations.unsqueeze(-2).repeat(
                *([1] * (len(observations.shape) - 1)), 
                self.config["actor_num_samples"], 
                1
            )
            actions = self.compute_flow_actions(observations_expanded, noises)
            actions = torch.clamp(actions, -1, 1)
            
            if self.config["q_agg"] == "mean":
                q = self.network.select("critic")(observations_expanded, actions).mean(dim=0)
            else:
                q = self.network.select("critic")(observations_expanded, actions).min(dim=0)[0]
                
            indices = torch.argmax(q, dim=-1)
            actions = torch.gather(
                actions, 
                -2, 
                indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, action_dim)
            ).squeeze(-2)

        return actions

    def compute_flow_actions(self, observations: torch.Tensor, noises: torch.Tensor):
        """Compute actions from the BC flow model using the Euler method."""
        if self.config['encoder'] is not None:
            observations = self.network.select('actor_bc_flow_encoder')(observations)
            
        actions = noises
        # Euler method
        for i in range(self.config['flow_steps']):
            t = torch.full(
                (*observations.shape[:-1], 1), 
                i / self.config['flow_steps'],
                device=observations.device
            )
            vels = self.network.select('actor_bc_flow')(observations, actions, t, is_encoded=True)
            actions = actions + vels / self.config['flow_steps']
            
        actions = torch.clamp(actions, -1, 1)
        return actions

    @classmethod
    def create(cls, seed: int, ex_observations: torch.Tensor, ex_actions: torch.Tensor, config: Dict[str, Any], device: torch.device):
        """Create a new agent."""

        ex_times = ex_actions[..., :1]
        ob_dims = list(ex_observations.shape)
        action_dim = ex_actions.shape[-1]
        
        if config["action_chunking"]:
            full_actions = ex_actions.repeat(1, config["horizon_length"])
        else:
            full_actions = ex_actions
        full_action_dim = full_actions.shape[-1]

        # Define encoders
        encoders = {}
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['critic'] = encoder_module()
            encoders['actor_bc_flow'] = encoder_module()
            encoders['actor_onestep_flow'] = encoder_module()

        # Define networks
        obs_dim = np.prod(ob_dims[1:]) if len(ob_dims) > 1 else ob_dims[0]
        
        critic_def = Value(
            obs_dim=obs_dim,
            hidden_dims=config['value_hidden_dims'],
            action_dim=full_action_dim,
            layer_norm=config['layer_norm'],
            num_ensembles=config['num_qs'],
            encoder=encoders.get('critic'),
        )

        actor_bc_flow_def = ActorVectorField(
            obs_dim=obs_dim,
            action_dim=full_action_dim,
            hidden_dims=config['actor_hidden_dims'],
            layer_norm=config['actor_layer_norm'],
            encoder=encoders.get('actor_bc_flow'),
            use_fourier_features=config["use_fourier_features"],
            fourier_feature_dim=config["fourier_feature_dim"],
        )
        
        actor_onestep_flow_def = ActorVectorField(
            obs_dim=obs_dim,
            action_dim=full_action_dim,
            hidden_dims=config['actor_hidden_dims'],
            layer_norm=config['actor_layer_norm'],
            encoder=encoders.get('actor_onestep_flow'),
        )

        networks = {
            'actor_bc_flow': actor_bc_flow_def,
            'actor_onestep_flow': actor_onestep_flow_def,
            'critic': critic_def,
            'target_critic': copy.deepcopy(critic_def),
        }
        
        if encoders.get('actor_bc_flow') is not None:
            networks['actor_bc_flow_encoder'] = encoders.get('actor_bc_flow')

        network_def = ModuleDict(networks).to(device)
        
        if config["weight_decay"] > 0.:
            optimizer = optim.AdamW(network_def.parameters(), lr=config['lr'], weight_decay=config["weight_decay"])
        else:
            optimizer = optim.Adam(network_def.parameters(), lr=config['lr'])
            
        network = TrainState.create(network_def, optimizer=optimizer)

        # Initialize target critic parameters
        with torch.no_grad():
            target_critic = network.model_def.modules_dict['target_critic']
            critic = network.model_def.modules_dict['critic']
            target_critic.load_state_dict(critic.state_dict())

        config['ob_dims'] = ob_dims
        config['action_dim'] = action_dim

        return cls(network=network, config=config)

    def replace(self, **kwargs):
        """Create a new agent with updated attributes."""
        new_network = kwargs.get('network', self.network)
        new_config = kwargs.get('config', self.config)
        return ACFQLAgent(new_network, new_config)


def get_config():
    """Get default configuration."""
    config = {
        'agent_name': 'acfql',
        'ob_dims': None,  # Will be set automatically
        'action_dim': None,  # Will be set automatically
        'lr': 3e-4,
        'batch_size': 256,
        'actor_hidden_dims': (512, 512, 512, 512),
        'value_hidden_dims': (512, 512, 512, 512),
        'layer_norm': True,
        'actor_layer_norm': False,
        'discount': 0.99,
        'tau': 0.005,
        'q_agg': 'mean',
        'alpha': 100.0,
        'num_qs': 2,
        'flow_steps': 10,
        'normalize_q_loss': False,
        'encoder': None,
        'horizon_length': 4,
        'action_chunking': True,
        'actor_type': "distill-ddpg",
        'actor_num_samples': 32,
        'use_fourier_features': False,
        'fourier_feature_dim': 64,
        'weight_decay': 0.,
    }
    return config


if __name__ == "__main__":
    # Test case
    print("Testing ACFQLAgent...")
    
    # Create test data
    batch_size = 32
    obs_dim = 64
    action_dim = 8
    horizon_length = 4
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Example observations and actions
    ex_observations = torch.randn(1, obs_dim).to(device)
    ex_actions = torch.randn(1, action_dim).to(device)
    
    # Get config and create agent
    config = get_config()
    config['horizon_length'] = horizon_length
    
    agent = ACFQLAgent.create(
        seed=42,
        ex_observations=ex_observations,
        ex_actions=ex_actions,
        config=config,
        device=device
    )
    
    print(f"Agent created successfully!")
    print(f"Config: {agent.config}")
    
    # Create a test batch
    batch = {
        'observations': torch.randn(batch_size, obs_dim).to(device),
        'actions': torch.randn(batch_size, horizon_length, action_dim).to(device),
        'next_observations': torch.randn(batch_size, horizon_length, obs_dim).to(device),
        'rewards': torch.randn(batch_size, horizon_length).to(device),
        'masks': torch.ones(batch_size, horizon_length).to(device),
        'valid': torch.ones(batch_size, horizon_length).to(device),
    }
    
    # Test sample actions
    print("Testing action sampling...")
    actions = agent.sample_actions(batch['observations'][:5])
    print(f"Sampled actions shape: {actions.shape}")
    
    # Test loss computation
    print("Testing loss computation...")
    loss, info = agent.total_loss(batch)
    print(f"Total loss: {loss.item():.4f}")
    print(f"Loss info: {info}")
    
    # Test update
    print("Testing agent update...")
    new_agent, update_info = agent.update(batch)
    print(f"Update info: {update_info}")
    
    print("All tests passed!")