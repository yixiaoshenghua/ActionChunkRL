from typing import Callable, Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def default_init():
    """Default Xavier uniform initialization"""
    return nn.init.xavier_uniform_

class MLP(nn.Module):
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
        
        # Note: input_dim will be inferred from first forward pass
        self._built = False
        
    def _build_layers(self, input_dim: int):
        """Build layers when input dimension is known"""
        prev_dim = input_dim
        
        for i, size in enumerate(self.hidden_dims):
            # Create dense layer with Xavier uniform initialization
            layer = nn.Linear(prev_dim, size)
            
            # Apply Xavier uniform initialization
            if i + 1 == len(self.hidden_dims) and self.scale_final is not None:
                # Scale final layer initialization
                nn.init.xavier_uniform_(layer.weight, gain=self.scale_final)
            else:
                nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
            
            self.layers.append(layer)
            
            # Add layer norm if needed
            if self.use_layer_norm:
                self.layer_norms.append(nn.LayerNorm(size))
            
            # Add dropout if needed
            if self.dropout_rate is not None and self.dropout_rate > 0:
                self.dropouts.append(nn.Dropout(self.dropout_rate))
            
            prev_dim = size
        
        self._built = True

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        # Build layers if not already built
        if not self._built:
            self._build_layers(x.shape[-1])
        
        # Set training mode for dropout
        if training:
            self.train()
        else:
            self.eval()
        
        for i, layer in enumerate(self.layers):
            x = layer(x)
            
            # Apply dropout, layer norm, and activation for all layers except possibly the last
            if i + 1 < len(self.hidden_dims) or self.activate_final:
                if self.dropouts is not None:
                    x = self.dropouts[i](x)
                
                if self.layer_norms is not None:
                    x = self.layer_norms[i](x)
                
                x = self.activations(x)
        
        # Apply p-norm if specified
        if self.use_pnorm:
            norm = torch.norm(x, dim=-1, keepdim=True).clamp(min=1e-10)
            x = x / norm
            
        return x


if __name__ == "__main__":
    # Test basic functionality
    print("Testing MLP implementation...")
    
    # Test 1: Basic MLP
    mlp1 = MLP(hidden_dims=[64, 32, 10])
    x1 = torch.randn(5, 20)  # batch_size=5, input_dim=20
    output1 = mlp1(x1)
    print(f"Test 1 - Basic MLP: Input shape {x1.shape} -> Output shape {output1.shape}")
    assert output1.shape == (5, 10), f"Expected (5, 10), got {output1.shape}"
    
    # Test 2: MLP with layer norm and dropout
    mlp2 = MLP(
        hidden_dims=[128, 64, 16], 
        use_layer_norm=True, 
        dropout_rate=0.1,
        activate_final=True
    )
    x2 = torch.randn(3, 50)
    output2_train = mlp2(x2, training=True)
    output2_eval = mlp2(x2, training=False)
    print(f"Test 2 - With layer norm/dropout: Input shape {x2.shape} -> Output shape {output2_train.shape}")
    assert output2_train.shape == (3, 16), f"Expected (3, 16), got {output2_train.shape}"
    
    # Test 3: MLP with p-norm
    mlp3 = MLP(hidden_dims=[32, 16], use_pnorm=True)
    x3 = torch.randn(4, 10)
    output3 = mlp3(x3)
    # Check that output is normalized
    norms = torch.norm(output3, dim=-1)
    print(f"Test 3 - P-norm: Output norms {norms.detach().numpy()}")
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6), "P-norm failed"
    
    # Test 4: MLP with custom activation and scale_final
    mlp4 = MLP(
        hidden_dims=[40, 20], 
        activations=torch.tanh,
        scale_final=0.1
    )
    x4 = torch.randn(2, 15)
    output4 = mlp4(x4)
    print(f"Test 4 - Custom activation/scale: Input shape {x4.shape} -> Output shape {output4.shape}")
    assert output4.shape == (2, 20), f"Expected (2, 20), got {output4.shape}"
    
    # Test 5: Single layer MLP
    mlp5 = MLP(hidden_dims=[8], activate_final=True)
    x5 = torch.randn(1, 5)
    output5 = mlp5(x5)
    print(f"Test 5 - Single layer: Input shape {x5.shape} -> Output shape {output5.shape}")
    assert output5.shape == (1, 8), f"Expected (1, 8), got {output5.shape}"
    
    print("All tests passed! ✓")
    
    # Demonstrate gradient flow
    print("\nTesting gradient flow...")
    mlp = MLP(hidden_dims=[32, 16, 8])
    x = torch.randn(2, 10, requires_grad=True)
    target = torch.randn(2, 8)
    
    output = mlp(x)
    loss = F.mse_loss(output, target)
    loss.backward()
    
    print(f"Input gradient norm: {x.grad.norm().item():.6f}")
    print("Gradient flow test passed! ✓")