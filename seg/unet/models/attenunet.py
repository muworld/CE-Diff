from monai.networks.nets import AttentionUnet
import torch

class Binary_AttentionUnet(AttentionUnet):
    def __init__(self, spatial_dims, in_channels, out_channels, channels, strides, dropout):
        super().__init__(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            channels=channels,
            strides=strides,
            dropout=dropout,
        )
    def forward(self, x):
        x = super().forward(x)
        x = torch.sigmoid(x)
        return x

def get_attenunet_model(in_channels=3, 
                        out_channels=1, 
                        channels=(16, 32, 64, 128, 256), 
                        strides=(2, 2, 2, 2),
    ):
    """
    Create an Attention U-Net model.

    Parameters:
    - in_channels (int): Number of input channels.
    - out_channels (int): Number of output channels.
    - channels (tuple): Tuple defining the number of channels at each layer.
    - strides (tuple): Tuple defining the stride at each layer.

    Returns:
    - AttentionUnet: An instance of the Attention U-Net model.
    """
    model_0 = Binary_AttentionUnet if out_channels == 1 else AttentionUnet
    model = model_0(
        spatial_dims=2,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=channels,
        strides=strides,
        dropout=0.1,
    )
    return model
