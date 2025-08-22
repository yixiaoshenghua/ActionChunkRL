import functools
import glob
import os
import pickle
from typing import Any, Dict, Mapping, Sequence, Optional, Callable
import torch
import torch.nn as nn
import numpy as np

def tree_map(func, tree):
    if isinstance(tree, np.ndarray):
        return func(tree)
    elif isinstance(tree, dict):
        return {k: tree_map(func, v) for k, v in tree.items()}
    elif isinstance(tree, (list, tuple)):
        return type(tree)(tree_map(func, x) for x in tree)
    else:
        return tree 

class ModuleDict(nn.Module):
    """A dictionary of modules.

    This allows sharing parameters between modules and provides a convenient way to access them.

    Attributes:
        modules: Dictionary of modules.
    """

    def __init__(self, modules: Dict[str, nn.Module]):
        super().__init__()
        self.modules_dict = nn.ModuleDict(modules)

    def forward(self, *args, name: Optional[str] = None, **kwargs):
        """Forward pass.

        For initialization, call with `name=None` and provide the arguments for each module in `kwargs`.
        Otherwise, call with `name=<module_name>` and provide the arguments for that module.
        """
        if name is None:
            if kwargs.keys() != self.modules_dict.keys():
                raise ValueError(
                    f'When `name` is not specified, kwargs must contain the arguments for each module. '
                    f'Got kwargs keys {kwargs.keys()} but module keys {self.modules_dict.keys()}'
                )
            out = {}
            for key, value in kwargs.items():
                if isinstance(value, Mapping):
                    out[key] = self.modules_dict[key](**value)
                elif isinstance(value, Sequence):
                    out[key] = self.modules_dict[key](*value)
                else:
                    out[key] = self.modules_dict[key](value)
            return out

        return self.modules_dict[name](*args, **kwargs)


class TrainState:
    """Custom train state for models.

    Attributes:
        step: Counter to keep track of the training steps. It is incremented by 1 after each `apply_gradients` call.
        apply_fn: Apply function of the model.
        model_def: Model definition.
        params: Parameters of the model.
        optimizer: PyTorch optimizer.
    """

    def __init__(self, step: int, apply_fn: Callable, model_def: nn.Module, 
                 params: Dict[str, torch.Tensor], optimizer: Optional[torch.optim.Optimizer] = None):
        self.step = step
        self.apply_fn = apply_fn
        self.model_def = model_def
        self.params = params
        self.optimizer = optimizer

    @classmethod
    def create(cls, model_def: nn.Module, params: Optional[Dict[str, torch.Tensor]] = None, 
               optimizer: Optional[torch.optim.Optimizer] = None, **kwargs):
        """Create a new train state."""
        if params is None:
            params = dict(model_def.named_parameters())
        
        def apply_fn(model, *args, **kwargs):
            return model(*args, **kwargs)

        return cls(
            step=1,
            apply_fn=apply_fn,
            model_def=model_def,
            params=params,
            optimizer=optimizer,
            **kwargs,
        )

    def __call__(self, *args, params: Optional[Dict[str, torch.Tensor]] = None, 
                 method: Optional[str] = None, **kwargs):
        """Forward pass.

        When `params` is not provided, it uses the stored parameters.

        Args:
            *args: Arguments to pass to the model.
            params: Parameters to use for the forward pass. If `None`, uses stored parameters.
            method: Method to call in the model. If `None`, uses the default forward method.
            **kwargs: Keyword arguments to pass to the model.
        """
        if params is not None:
            # Temporarily set model parameters
            original_params = dict(self.model_def.named_parameters())
            with torch.no_grad():
                for name, param in params.items():
                    if hasattr(self.model_def, name.replace('.', '_')):
                        getattr(self.model_def, name.replace('.', '_')).data = param
            
        if method is not None:
            method_fn = getattr(self.model_def, method)
            result = method_fn(*args, **kwargs)
        else:
            result = self.apply_fn(self.model_def, *args, **kwargs)
            
        if params is not None:
            # Restore original parameters
            with torch.no_grad():
                for name, param in original_params.items():
                    if hasattr(self.model_def, name.replace('.', '_')):
                        getattr(self.model_def, name.replace('.', '_')).data = param.data
                        
        return result

    def select(self, name: str):
        """Helper function to select a module from a `ModuleDict`."""
        return functools.partial(self, name=name)

    def apply_gradients(self, grads: Optional[Dict[str, torch.Tensor]] = None, **kwargs):
        """Apply the gradients and return the updated state."""
        if self.optimizer is not None:
            self.optimizer.step()
            new_params = dict(self.model_def.named_parameters())
        else:
            # Manual gradient update if no optimizer provided
            new_params = {}
            for name, param in self.params.items():
                if grads and name in grads:
                    new_params[name] = param - grads[name]  # Simple SGD update
                else:
                    new_params[name] = param

        # Create new state
        new_state = TrainState(
            step=self.step + 1,
            apply_fn=self.apply_fn,
            model_def=self.model_def,
            params=new_params,
            optimizer=self.optimizer
        )
        
        # Update with additional kwargs
        for key, value in kwargs.items():
            setattr(new_state, key, value)
            
        return new_state

    def apply_loss_fn(self, loss_fn: Callable):
        """Apply the loss function and return the updated state and info.

        It additionally computes the gradient statistics and adds them to the dictionary.
        """
        # Enable gradient computation
        for param in self.model_def.parameters():
            param.requires_grad_(True)
            
        # Clear gradients
        if self.optimizer:
            self.optimizer.zero_grad()
        else:
            for param in self.model_def.parameters():
                if param.grad is not None:
                    param.grad.zero_()

        # Compute loss and gradients
        loss, info = loss_fn(self.params)
        loss.backward()

        # Compute gradient statistics
        grad_values = []
        grad_norms = []
        
        for param in self.model_def.parameters():
            if param.grad is not None:
                grad_values.append(param.grad.flatten())
                grad_norms.append(torch.norm(param.grad))

        if grad_values:
            all_grads = torch.cat(grad_values)
            final_grad_max = torch.max(all_grads)
            final_grad_min = torch.min(all_grads)
            final_grad_norm = torch.norm(torch.stack(grad_norms), p=1)
        else:
            final_grad_max = torch.tensor(0.0)
            final_grad_min = torch.tensor(0.0)
            final_grad_norm = torch.tensor(0.0)

        info.update({
            'grad/max': final_grad_max.item(),
            'grad/min': final_grad_min.item(),
            'grad/norm': final_grad_norm.item(),
        })

        # Extract gradients for manual updates if needed
        grads = {}
        for name, param in self.model_def.named_parameters():
            if param.grad is not None:
                grads[name] = param.grad.clone()

        return self.apply_gradients(grads=grads), info

    def replace(self, **kwargs):
        """Create a new state with updated attributes."""
        new_state = TrainState(
            step=kwargs.get('step', self.step),
            apply_fn=self.apply_fn,
            model_def=self.model_def,
            params=kwargs.get('params', self.params),
            optimizer=kwargs.get('optimizer', self.optimizer)
        )
        
        # Add any additional attributes
        for key, value in kwargs.items():
            if key not in ['step', 'params', 'optimizer']:
                setattr(new_state, key, value)
                
        return new_state


def save_agent(agent: TrainState, save_dir: str, epoch: int):
    """Save the agent to a file.

    Args:
        agent: Agent.
        save_dir: Directory to save the agent.
        epoch: Epoch number.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    save_dict = {
        'model_state_dict': agent.model_def.state_dict(),
        'optimizer_state_dict': agent.optimizer.state_dict() if agent.optimizer else None,
        'step': agent.step,
        'params': agent.params
    }
    
    save_path = os.path.join(save_dir, f'params_{epoch}.pkl')
    with open(save_path, 'wb') as f:
        pickle.dump(save_dict, f)

    print(f'Saved to {save_path}')


def restore_agent_with_file(agent: TrainState, file_path: str):
    """Just like restore_agent() but expect file_path to include restore_epoch"""
    assert os.path.exists(file_path), f'File {file_path} does not exist'
    
    with open(file_path, 'rb') as f:
        load_dict = pickle.load(f)

    agent.model_def.load_state_dict(load_dict['model_state_dict'])
    if agent.optimizer and load_dict['optimizer_state_dict']:
        agent.optimizer.load_state_dict(load_dict['optimizer_state_dict'])
    
    agent.step = load_dict['step']
    agent.params = load_dict['params']

    print(f'Restored from {file_path}')
    return agent


def restore_agent(agent: TrainState, restore_path: str, restore_epoch: int):
    """Restore the agent from a file.

    Args:
        agent: Agent.
        restore_path: Path to the directory containing the saved agent.
        restore_epoch: Epoch number.
    """
    candidates = glob.glob(restore_path)
    assert len(candidates) == 1, f'Found {len(candidates)} candidates: {candidates}'

    restore_file_path = os.path.join(candidates[0], f'params_{restore_epoch}.pkl')
    return restore_agent_with_file(agent, restore_file_path)


if __name__ == "__main__":
    # Test ModuleDict
    linear1 = nn.Linear(10, 5)
    linear2 = nn.Linear(5, 2)
    modules = {"encoder": linear1, "decoder": linear2}
    module_dict = ModuleDict(modules)
    
    # Test forward with name specified
    x = torch.randn(3, 10)
    encoder_out = module_dict(x, name="encoder")
    print(f"Encoder output shape: {encoder_out.shape}")
    
    # Test forward with kwargs
    decoder_out = module_dict(name=None, encoder=x, decoder=encoder_out)
    print(f"Decoder output shape: {decoder_out['decoder'].shape}")
    
    # Test TrainState
    model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    train_state = TrainState.create(model, optimizer=optimizer)
    
    # Test forward pass
    x = torch.randn(5, 10)
    output = train_state(x)
    print(f"Model output shape: {output.shape}")
    
    # Test loss function application
    def loss_fn(params):
        y_pred = train_state(x)
        y_true = torch.randn(5, 1)
        loss = torch.nn.functional.mse_loss(y_pred, y_true)
        info = {"loss": loss.item()}
        return loss, info
    
    new_state, info = train_state.apply_loss_fn(loss_fn)
    print(f"Loss: {info['loss']:.4f}")
    print(f"Grad norm: {info['grad/norm']:.4f}")
    
    # Test save/restore functionality
    test_dir = "./test_checkpoints"
    save_agent(train_state, test_dir, epoch=1)
    
    # Create a new state and restore
    new_model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 1))
    new_optimizer = torch.optim.Adam(new_model.parameters(), lr=0.01)
    new_train_state = TrainState.create(new_model, optimizer=new_optimizer)
    
    restored_state = restore_agent_with_file(new_train_state, f"{test_dir}/params_1.pkl")
    print("Successfully saved and restored agent!")
    
    # Cleanup
    import shutil
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)