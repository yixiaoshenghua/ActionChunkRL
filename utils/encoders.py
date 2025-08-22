import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Sequence
import functools

# Note: The original implementation used flax.linen.Module, which infers input
# shapes. In PyTorch, we must explicitly define input channels for convolutional
# layers and input features for linear layers. We use nn.LazyLinear in the MLP
# to maintain a similar flexible interface. For convolutional layers, `in_channels`
# must be provided during initialization.

class MLP(nn.Module):
    """
    A simple Multi-Layer Perceptron (MLP) implemented in PyTorch.
    It uses LazyLinear layers to avoid requiring an explicit input dimension.
    """
    def __init__(self, hidden_dims: Sequence[int], activate_final: bool = False, layer_norm: bool = False):
        super().__init__()
        # Store for potential inspection later
        self.hidden_dims = hidden_dims
        
        layers = []
        num_layers = len(hidden_dims)
        for i, dim in enumerate(hidden_dims):
            layers.append(nn.LazyLinear(dim))
            if layer_norm:
                # In PyTorch, LayerNorm is typically applied after the linear transformation.
                layers.append(nn.LayerNorm(dim))
            
            # Apply activation if it's not the last layer OR if activate_final is True
            if i < num_layers - 1 or activate_final:
                layers.append(nn.ReLU())
        
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class ResnetStack(nn.Module):
    """
    PyTorch implementation of the ResNet stack from the IMPALA paper.
    """
    def __init__(self, in_channels: int, num_features: int, num_blocks: int, max_pooling: bool = True):
        super().__init__()
        
        # Initial convolution.
        # We use padding=1 for a 3x3 kernel to achieve 'SAME' padding behavior.
        self.conv_in = nn.Conv2d(
            in_channels=in_channels,
            out_channels=num_features,
            kernel_size=3, stride=1, padding=1
        )
        
        self.max_pool = None
        if max_pooling:
            # Padding=1 for a 3x3 kernel and 2x2 stride approximates 'SAME' pooling.
            self.max_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Create pairs of conv layers for the residual blocks.
        self.blocks = nn.ModuleList()
        for _ in range(num_blocks):
            # Each block consists of two conv layers.
            self.blocks.append(
                nn.ModuleDict({
                    'conv1': nn.Conv2d(num_features, num_features, kernel_size=3, stride=1, padding=1),
                    'conv2': nn.Conv2d(num_features, num_features, kernel_size=3, stride=1, padding=1),
                })
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Initial conv and optional pooling.
        conv_out = self.conv_in(x)
        if self.max_pool is not None:
            conv_out = self.max_pool(conv_out)

        # Residual blocks.
        for block in self.blocks:
            block_input = conv_out
            
            # Main path.
            conv_out = F.relu(conv_out)
            conv_out = block['conv1'](conv_out)
            conv_out = F.relu(conv_out)
            conv_out = block['conv2'](conv_out)
            
            # Add residual connection.
            conv_out += block_input

        return conv_out


class FlaxLayerNorm(nn.Module):
    """
    A LayerNorm implementation that mimics the default behavior of flax.linen.LayerNorm,
    which normalizes over the last (features) axis.
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input x is expected in (N, C, H, W) format.
        # Flax nn.LayerNorm normalizes over the last axis (features).
        # To replicate this, we permute to (N, H, W, C), normalize, and permute back.
        x = x.permute(0, 2, 3, 1) # (N, H, W, C)
        x = F.layer_norm(x, (x.size(-1),))
        x = x.permute(0, 3, 1, 2) # (N, C, H, W)
        return x


class ImpalaEncoder(nn.Module):
    """
    PyTorch implementation of the IMPALA convolutional encoder.
    """
    def __init__(self,
                 in_channels: int,
                 width: int = 1,
                 stack_sizes: tuple = (16, 32, 32),
                 num_blocks: int = 2,
                 dropout_rate: float = 0.0,
                 mlp_hidden_dims: Sequence[int] = (512,),
                 layer_norm: bool = False):
        super().__init__()
        self.dropout_rate = dropout_rate
        self.use_layer_norm = layer_norm

        # --- Convolutional Stacks ---
        self.stack_blocks = nn.ModuleList()
        current_channels = in_channels
        for num_features in stack_sizes:
            scaled_features = num_features * width
            self.stack_blocks.append(
                ResnetStack(
                    in_channels=current_channels,
                    num_features=scaled_features,
                    num_blocks=num_blocks,
                )
            )
            current_channels = scaled_features
        
        if self.use_layer_norm:
            self.layer_norm = FlaxLayerNorm()

        # --- MLP Head ---
        self.mlp = MLP(
            hidden_dims=mlp_hidden_dims,
            activate_final=True,
            layer_norm=self.use_layer_norm,
        )

    def forward(self, x: torch.Tensor, train: bool = True, cond_var=None) -> torch.Tensor:
        """
        Forward pass for the IMPALA encoder.
        
        Args:
            x (torch.Tensor): Input tensor, expected as (N, H, W, C) in uint8 format.
            train (bool): Flag to control training-specific behavior like dropout.
            cond_var: Unused argument, kept for API compatibility with original code.
        
        Returns:
            torch.Tensor: The encoded feature vector.
        """
        # 1. Preprocessing and permute.
        # Original JAX/Flax expects (N, H, W, C). PyTorch Conv2D expects (N, C, H, W).
        x = x.to(torch.float32) / 255.0
        x = x.permute(0, 3, 1, 2)

        # 2. Pass through convolutional stacks.
        for stack in self.stack_blocks:
            x = stack(x)
            if self.dropout_rate > 0:
                # Use F.dropout to respect the `train` flag directly.
                x = F.dropout(x, p=self.dropout_rate, training=train)

        # 3. Final layers before MLP.
        x = F.relu(x)
        if self.use_layer_norm:
            x = self.layer_norm(x)
        
        # 4. Flatten for MLP.
        x = torch.flatten(x, start_dim=1)

        # 5. Pass through MLP head.
        x = self.mlp(x)

        return x


# To replicate the original module dictionary, we must provide a default value
# for `in_channels`. Here we assume 3, as is common for RGB images.
# For other inputs (e.g., grayscale or stacked frames), this would need to be adjusted.
DEFAULT_IN_CHANNELS = 3

encoder_modules = {
    'impala': functools.partial(ImpalaEncoder, in_channels=DEFAULT_IN_CHANNELS),
    'impala_debug': functools.partial(ImpalaEncoder, in_channels=DEFAULT_IN_CHANNELS, num_blocks=1, stack_sizes=(4, 4)),
    'impala_small': functools.partial(ImpalaEncoder, in_channels=DEFAULT_IN_CHANNELS, num_blocks=1),
    'impala_large': functools.partial(ImpalaEncoder, in_channels=DEFAULT_IN_CHANNELS, stack_sizes=(64, 128, 128), mlp_hidden_dims=(1024,)),
}


if __name__ == '__main__':
    # --- Test Configuration ---
    BATCH_SIZE = 4
    HEIGHT = 84
    WIDTH = 84
    CHANNELS = 3  # For RGB images
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"--- Running PyTorch IMPALA Encoder Test on {DEVICE} ---")

    # 1. Create a sample input tensor.
    # The model expects a (N, H, W, C) uint8 tensor.
    dummy_input = torch.randint(
        0, 256,
        (BATCH_SIZE, HEIGHT, WIDTH, CHANNELS),
        dtype=torch.uint8,
        device=DEVICE
    )
    print(f"\nInput tensor shape: {dummy_input.shape}")
    print(f"Input tensor dtype: {dummy_input.dtype}")

    # 2. Instantiate the 'impala_debug' model.
    # We must explicitly provide `in_channels` for PyTorch models.
    model = ImpalaEncoder(
        in_channels=CHANNELS,
        num_blocks=1,
        stack_sizes=(4, 4)
    ).to(DEVICE)
    
    print("\nModel architecture:")
    print(model)

    # 3. Test in training mode (train=True).
    print("\n--- Testing in training mode (train=True) ---")
    output_train = model(dummy_input, train=True)
    print(f"Output shape (train=True): {output_train.shape}")
    print(f"Output dtype: {output_train.dtype}")

    # 4. Test in evaluation mode (train=False).
    print("\n--- Testing in evaluation mode (train=False) ---")
    output_eval = model(dummy_input, train=False)
    print(f"Output shape (train=False): {output_eval.shape}")

    # 5. Verify the model runs without error.
    assert output_train.shape == output_eval.shape
    assert output_train.shape[0] == BATCH_SIZE
    assert output_train.shape[1] == model.mlp.hidden_dims[-1]
    print("\n--- Basic Test Successful! ---")

    # 6. Test a model with LayerNorm and Dropout to verify their functionality.
    print("\n--- Testing 'impala_small' with LayerNorm and Dropout ---")
    model_ln_dropout = ImpalaEncoder(
        in_channels=CHANNELS,
        num_blocks=1,         # 'impala_small' spec
        dropout_rate=0.5,
        layer_norm=True
    ).to(DEVICE)

    # In train mode, dropout is active.
    output_ln_dropout_train = model_ln_dropout(dummy_input, train=True)
    # In eval mode, dropout is inactive.
    output_ln_dropout_eval = model_ln_dropout(dummy_input, train=False)

    # With a high probability, the outputs should differ due to dropout.
    outputs_are_different = not torch.allclose(output_ln_dropout_train, output_ln_dropout_eval)
    
    print(f"Output shape with LN/Dropout: {output_ln_dropout_train.shape}")
    print(f"Train and Eval outputs are different: {outputs_are_different}")
    assert outputs_are_different, "Dropout did not have an effect; outputs were identical."
    print("--- LN/Dropout Test Successful! ---")