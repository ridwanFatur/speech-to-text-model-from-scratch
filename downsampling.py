import torch
import torch.nn as nn
import config

class ResidualDownSampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, kernel_size=4):
        super().__init__()
        padding_val = (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding_val,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        padding = (kernel_size - 1) // 2
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding 
        )
        self.relu = nn.ReLU()
        if in_channels != out_channels or stride != 1:
            self.residual_proj = nn.Conv1d(
                in_channels, 
                out_channels, 
                kernel_size=1, 
                stride=stride,
                padding=0
            )
        else:
            self.residual_proj = nn.Identity()

    def forward(self, x):
        residual = self.residual_proj(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        if out.shape[-1] != residual.shape[-1]:
            min_len = min(out.shape[-1], residual.shape[-1])
            out = out[..., :min_len]
            residual = residual[..., :min_len]
        out = out + residual
        return self.relu(out)

class DownsamplingNetwork(nn.Module):
    def __init__(
        self,
        embedding_dim=config.EMBEDDING_DIM,
        hidden_dim=config.HIDDEN_DIM,
        in_channels=config.INPUT_CHANNELS,
        initial_mean_pooling_kernel_size=config.INITIAL_POOLING_KERNEL,
        strides=config.STRIDES,
    ):
        super().__init__()
        self.layers = nn.ModuleList()
        self.mean_pooling = nn.AvgPool1d(
            kernel_size=initial_mean_pooling_kernel_size,
            stride=initial_mean_pooling_kernel_size 
        )
        current_in_channels = in_channels
        for i, s in enumerate(strides):
            block_in = current_in_channels if i == 0 else hidden_dim
            self.layers.append(
                ResidualDownSampleBlock(
                    in_channels=block_in,
                    out_channels=hidden_dim,
                    stride=s,
                    kernel_size=config.KERNEL_SIZE,
                )
            )
        self.final_conv = nn.Conv1d(
            hidden_dim,
            embedding_dim,
            kernel_size=4,
            padding="same",
        )

    def forward(self, x):
        x = self.mean_pooling(x)
        for layer in self.layers:
            x = layer(x)
        x = self.final_conv(x)  
        x = x.transpose(1, 2)   
        return x


