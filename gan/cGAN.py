import torch
import torch.nn as nn
from models.architectures.pix2pix.generator_discriminator import UnetGenerator

class NoiseUnetGenerator(UnetGenerator):

    def forward(self, mask, noise=None):
        """
        Forward pass through the generator.
        Args:
            mask (Tensor): The input image (e.g., segmentation mask).
            noise (Tensor): The random noise input.
        
        Returns:
            Tensor: The generated image.
        """
        if noise is None:
            noise = torch.randn_like(mask, device=mask.device)
        combined_input = torch.cat([mask, noise], dim=1) # Concatenate along channel dimension

        return self.model(combined_input)  # Pass through U-Net model
