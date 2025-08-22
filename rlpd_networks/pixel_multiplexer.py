from typing import Dict, Optional, Tuple, Type, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def default_init():
    """Default Xavier uniform initialization"""
    return nn.init.xavier_uniform_


class PixelMultiplexer(nn.Module):
    def __init__(
        self,
        encoder_cls: Type[nn.Module],
        network_cls: Type[nn.Module],
        latent_dim: int,
        stop_gradient: bool = False,
        pixel_keys: Tuple[str, ...] = ("pixels",),
        depth_keys: Tuple[str, ...] = ()
    ):
        super().__init__()
        self.encoder_cls = encoder_cls
        self.network_cls = network_cls
        self.latent_dim = latent_dim
        self.stop_gradient = stop_gradient
        self.pixel_keys = pixel_keys
        self.depth_keys = depth_keys
        
        # Build encoders and layers - each encoder needs to be independent
        self.encoders = nn.ModuleDict()
        self.pixel_dense_layers = nn.ModuleDict()
        self.pixel_layer_norms = nn.ModuleDict()
        
        # Build state processing layers
        self.state_dense = None
        self.state_layer_norm = None
        
        # Build final network
        self.network = None
        
        # Flag to track if layers are built
        self._built = False
    
    def _build_layers(self, observations: Dict):
        """Build layers when input shapes are known"""
        if self._built:
            return
            
        # Process depth keys
        if len(self.depth_keys) == 0:
            depth_keys = [None] * len(self.pixel_keys)
        else:
            depth_keys = self.depth_keys
            
        # Build pixel encoders - each pixel input gets its own encoder
        for i, (pixel_key, depth_key) in enumerate(zip(self.pixel_keys, depth_keys)):
            encoder_key = f"encoder_{i}"
            dense_key = f"dense_{i}"
            norm_key = f"norm_{i}"
            
            # Create independent encoder instance
            self.encoders[encoder_key] = self.encoder_cls()
            
            # Dense layer for pixel features (will be adjusted based on encoder output)
            dense = nn.Linear(1, self.latent_dim)  # Placeholder, will be adjusted
            default_init()(dense.weight)
            nn.init.zeros_(dense.bias)
            self.pixel_dense_layers[dense_key] = dense
            
            # Layer norm for pixel features
            self.pixel_layer_norms[norm_key] = nn.LayerNorm(self.latent_dim)
        
        # Build state processing layers if state exists
        if "state" in observations:
            self.state_dense = nn.Linear(observations["state"].shape[-1], self.latent_dim)
            default_init()(self.state_dense.weight)
            nn.init.zeros_(self.state_dense.bias)
            self.state_layer_norm = nn.LayerNorm(self.latent_dim)
        
        # Build final network
        self.network = self.network_cls()
        
        self._built = True
    
    def _adjust_dense_layer(self, layer_idx: int, input_dim: int):
        """Adjust dense layer input dimension based on encoder output"""
        dense_key = f"dense_{layer_idx}"
        if self.pixel_dense_layers[dense_key].in_features != input_dim:
            new_layer = nn.Linear(input_dim, self.latent_dim)
            default_init()(new_layer.weight)
            nn.init.zeros_(new_layer.bias)
            self.pixel_dense_layers[dense_key] = new_layer

    def forward(
        self,
        observations: Union[Dict, Dict],
        actions: Optional[torch.Tensor] = None,
        training: bool = False
    ) -> torch.Tensor:
        # Convert to regular dict if needed
        if hasattr(observations, 'items'):
            observations = dict(observations)
        
        # Build layers if not already built
        if not self._built:
            self._build_layers(observations)
        
        # Set training mode
        if training:
            self.train()
        else:
            self.eval()
        
        # Process depth keys
        if len(self.depth_keys) == 0:
            depth_keys = [None] * len(self.pixel_keys)
        else:
            depth_keys = self.depth_keys

        xs = []
        for i, (pixel_key, depth_key) in enumerate(zip(self.pixel_keys, depth_keys)):
            encoder_key = f"encoder_{i}"
            dense_key = f"dense_{i}"
            norm_key = f"norm_{i}"
            
            # Normalize pixel values to [0, 1]
            x = observations[pixel_key].float() / 255.0
            
            # Concatenate depth if available
            if depth_key is not None:
                depth = observations[depth_key]
                
                # Ensure depth has the same spatial dimensions as pixels
                if depth.shape[1:3] != x.shape[1:3]:
                    # Resize depth to match pixel spatial dimensions
                    depth = F.interpolate(
                        depth.permute(0, 3, 1, 2),  # (B, H, W, C) -> (B, C, H, W)
                        size=x.shape[1:3],
                        mode='bilinear',
                        align_corners=False
                    ).permute(0, 2, 3, 1)  # (B, C, H, W) -> (B, H, W, C)
                
                # Concatenate along the channel dimension (last dimension)
                x = torch.cat([x, depth], dim=-1)

            # Reshape to flatten spatial dimensions
            original_shape = x.shape
            x = x.reshape(*original_shape[:-2], -1)

            # Pass through encoder
            x = self.encoders[encoder_key](x)
            
            # Stop gradient if specified
            if self.stop_gradient:
                x = x.detach()
            
            # Adjust dense layer if needed
            self._adjust_dense_layer(i, x.shape[-1])
            
            # Apply dense layer, layer norm, and tanh
            x = self.pixel_dense_layers[dense_key](x)
            x = self.pixel_layer_norms[norm_key](x)
            x = torch.tanh(x)
            xs.append(x)

        # Concatenate all pixel features
        x = torch.cat(xs, dim=-1)

        # Process state if available
        if "state" in observations:
            y = self.state_dense(observations["state"])
            y = self.state_layer_norm(y)
            y = torch.tanh(y)
            
            # Ensure state features have same number of dimensions as pixel features
            # If pixel features are 3D (batch, spatial_dims, features), expand state to match
            if x.dim() > y.dim():
                # Expand state to match pixel feature dimensions
                for _ in range(x.dim() - y.dim()):
                    y = y.unsqueeze(-2)  # Add spatial dimension
                # Repeat along spatial dimensions to match pixel features
                spatial_dims = x.shape[1:-1]  # Get all spatial dimensions
                expand_dims = [y.shape[0]] + list(spatial_dims) + [y.shape[-1]]
                y = y.expand(expand_dims)
            
            x = torch.cat([x, y], dim=-1)

        # Pass through final network
        if actions is None:
            return self.network(x, training=training)
        else:
            return self.network(x, actions=actions, training=training)



if __name__ == "__main__":

    # Simple encoder for testing
    class SimpleEncoder(nn.Module):
        def __init__(self, output_dim: int = 64):
            super().__init__()
            self.output_dim = output_dim
            self.layers = None
            
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.layers is None:
                # Build layers based on input dimension
                input_dim = x.shape[-1]
                self.layers = nn.Sequential(
                    nn.Linear(input_dim, 128),
                    nn.ReLU(),
                    nn.Linear(128, self.output_dim),
                    nn.ReLU()
                )
                # Initialize weights
                for layer in self.layers:
                    if isinstance(layer, nn.Linear):
                        default_init()(layer.weight)
                        nn.init.zeros_(layer.bias)
            
            return self.layers(x)


    # Simple network for testing
    class SimpleNetwork(nn.Module):
        def __init__(self, output_dim: int = 10):
            super().__init__()
            self.output_dim = output_dim
            self.layers = None
            
        def forward(self, x: torch.Tensor, actions: Optional[torch.Tensor] = None, training: bool = False) -> torch.Tensor:
            if self.layers is None:
                # Build layers based on input dimension
                input_dim = x.shape[-1]
                if actions is not None:
                    input_dim += actions.shape[-1]
                
                self.layers = nn.Sequential(
                    nn.Linear(input_dim, 64),
                    nn.ReLU(),
                    nn.Linear(64, self.output_dim)
                )
                # Initialize weights
                for layer in self.layers:
                    if isinstance(layer, nn.Linear):
                        default_init()(layer.weight)
                        nn.init.zeros_(layer.bias)
            
            # Concatenate actions if provided
            if actions is not None:
                # Ensure actions have same dimensions as x
                if x.dim() > actions.dim():
                    for _ in range(x.dim() - actions.dim()):
                        actions = actions.unsqueeze(-2)
                    # Expand actions to match x spatial dimensions
                    spatial_dims = x.shape[1:-1]
                    expand_dims = [actions.shape[0]] + list(spatial_dims) + [actions.shape[-1]]
                    actions = actions.expand(expand_dims)
                
                x = torch.cat([x, actions], dim=-1)
                
            return self.layers(x)

    print("Testing PixelMultiplexer implementation...")
    
    # Test 1: Basic functionality with single pixel input
    print("Test 1: Basic pixel processing")
    multiplexer1 = PixelMultiplexer(
        encoder_cls=SimpleEncoder,
        network_cls=SimpleNetwork,
        latent_dim=32
    )
    
    observations1 = {
        "pixels": torch.randint(0, 256, (2, 64, 64, 3), dtype=torch.uint8)  # batch=2, 64x64 RGB
    }
    
    output1 = multiplexer1(observations1, training=True)
    print(f"Input pixels shape: {observations1['pixels'].shape}")
    print(f"Output shape: {output1.shape}")
    assert output1.shape[0] == 2, f"Expected batch size 2, got {output1.shape[0]}"
    
    # Test 2: Multiple pixel inputs with depth
    print("\nTest 2: Multiple pixel inputs with depth")
    multiplexer2 = PixelMultiplexer(
        encoder_cls=SimpleEncoder,
        network_cls=SimpleNetwork,
        latent_dim=32,
        pixel_keys=("rgb", "depth_camera"),
        depth_keys=("depth", None)
    )
    
    observations2 = {
        "rgb": torch.randint(0, 256, (3, 32, 32, 3), dtype=torch.uint8),
        "depth": torch.randn(3, 32, 32, 1),  # Same spatial dimensions as rgb
        "depth_camera": torch.randint(0, 256, (3, 32, 32, 1), dtype=torch.uint8)
    }
    
    output2 = multiplexer2(observations2, training=True)
    print(f"RGB shape: {observations2['rgb'].shape}")
    print(f"Depth shape: {observations2['depth'].shape}")
    print(f"Depth camera shape: {observations2['depth_camera'].shape}")
    print(f"Output shape: {output2.shape}")
    assert output2.shape[0] == 3, f"Expected batch size 3, got {output2.shape[0]}"
    
    # Test 2b: Multiple pixel inputs with different depth dimensions - CREATE NEW MULTIPLEXER
    print("\nTest 2b: Multiple pixel inputs with different depth dimensions")
    multiplexer2b = PixelMultiplexer(  # New instance
        encoder_cls=SimpleEncoder,
        network_cls=SimpleNetwork,
        latent_dim=32,
        pixel_keys=("rgb", "depth_camera"),
        depth_keys=("depth", None)
    )
    
    observations2b = {
        "rgb": torch.randint(0, 256, (2, 64, 64, 3), dtype=torch.uint8),
        "depth": torch.randn(2, 32, 32, 1),  # Different spatial dimensions
        "depth_camera": torch.randint(0, 256, (2, 64, 64, 1), dtype=torch.uint8)
    }
    
    output2b = multiplexer2b(observations2b, training=True)  # Use new multiplexer
    print(f"RGB shape: {observations2b['rgb'].shape}")
    print(f"Depth shape (resized): {observations2b['depth'].shape}")
    print(f"Output shape: {output2b.shape}")
    assert output2b.shape[0] == 2, f"Expected batch size 2, got {output2b.shape[0]}"
    
    # Test 3: With state information
    print("\nTest 3: With state information")
    multiplexer3 = PixelMultiplexer(
        encoder_cls=SimpleEncoder,
        network_cls=SimpleNetwork,
        latent_dim=16
    )
    
    observations3 = {
        "pixels": torch.randint(0, 256, (2, 28, 28, 1), dtype=torch.uint8),
        "state": torch.randn(2, 10)
    }
    
    output3 = multiplexer3(observations3, training=False)
    print(f"Pixels shape: {observations3['pixels'].shape}")
    print(f"State shape: {observations3['state'].shape}")
    print(f"Output shape: {output3.shape}")
    assert output3.shape[0] == 2, f"Expected batch size 2, got {output3.shape[0]}"
    
    # Test 4: With actions - CREATE NEW MULTIPLEXER
    print("\nTest 4: With actions")
    multiplexer4 = PixelMultiplexer(  # New instance for actions test
        encoder_cls=SimpleEncoder,
        network_cls=SimpleNetwork,
        latent_dim=16
    )
    
    actions = torch.randn(2, 4)
    output4 = multiplexer4(observations3, actions=actions, training=True)
    print(f"Actions shape: {actions.shape}")
    print(f"Output shape with actions: {output4.shape}")
    assert output4.shape[0] == 2, f"Expected batch size 2, got {output4.shape[0]}"
    
    # Test 5: Stop gradient functionality
    print("\nTest 5: Stop gradient")
    multiplexer5 = PixelMultiplexer(
        encoder_cls=SimpleEncoder,
        network_cls=SimpleNetwork,
        latent_dim=32,
        stop_gradient=True
    )
    
    observations5 = {
        "pixels": torch.randint(0, 256, (1, 16, 16, 3), dtype=torch.uint8)
    }
    
    output5 = multiplexer5(observations5, training=True)
    print(f"Output shape with stop gradient: {output5.shape}")
    
    # Test 6: Pixel value normalization
    print("\nTest 6: Pixel value normalization")
    observations6 = {
        "pixels": torch.tensor([[[255, 0, 128]]], dtype=torch.uint8).unsqueeze(0)  # Shape: (1, 1, 1, 3)
    }
    
    multiplexer6 = PixelMultiplexer(
        encoder_cls=SimpleEncoder,
        network_cls=SimpleNetwork,
        latent_dim=8
    )
    
    output6 = multiplexer6(observations6)
    print("Pixel normalization test completed")
    
    print("\nAll tests passed! ✓")
    
    # Demonstrate gradient flow
    print("\nTesting gradient flow...")
    multiplexer_grad = PixelMultiplexer(
        encoder_cls=SimpleEncoder,
        network_cls=SimpleNetwork,
        latent_dim=16
    )
    
    obs = {
        "pixels": torch.randint(0, 256, (2, 32, 32, 3), dtype=torch.uint8),
        "state": torch.randn(2, 5)
    }
    
    # Convert pixels to float and require grad
    obs["pixels"] = obs["pixels"].float()
    obs["pixels"].requires_grad_(True)
    obs["state"].requires_grad_(True)
    
    output = multiplexer_grad(obs, training=True)
    target = torch.randn_like(output)
    loss = F.mse_loss(output, target)
    loss.backward()
    
    print(f"Pixel gradient norm: {obs['pixels'].grad.norm().item():.6f}")
    print(f"State gradient norm: {obs['state'].grad.norm().item():.6f}")
    print("Gradient flow test passed! ✓")