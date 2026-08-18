import torch
import torch.nn as nn
import config

from downsampling import DownsamplingNetwork
from transformer import TransformerEncoder
from rvq import ResidualVectorQuantizer

class TranscribeModel(nn.Module):
    def __init__(
        self,
        num_codebooks: int = config.NUM_CODEBOOKS,
        codebook_size: int = config.CODEBOOK_SIZE,
        embedding_dim: int = config.EMBEDDING_DIM,
        vocab_size: int = 28,
        strides: list[int] = config.STRIDES,
        initial_mean_pooling_kernel_size: int = config.INITIAL_POOLING_KERNEL,
        num_transformer_layers: int = config.NUM_LAYERS,
        max_seq_length: int = config.MAX_SEQ_LENGTH,
        num_heads: int = config.NUM_HEADS,
    ):       
        super().__init__()
        self.options = {
            "num_codebooks": num_codebooks,
            "codebook_size": codebook_size,
            "embedding_dim": embedding_dim,
            "vocab_size": vocab_size,
            "strides": strides,
            "num_transformer_layers": num_transformer_layers,
            "initial_mean_pooling_kernel_size": initial_mean_pooling_kernel_size,
            "max_seq_length": max_seq_length,
            "num_heads": num_heads
        }  
        self.downsampling_network = DownsamplingNetwork(
            embedding_dim=embedding_dim,
            hidden_dim=embedding_dim // 2,
            in_channels=1,
            initial_mean_pooling_kernel_size=initial_mean_pooling_kernel_size,
            strides=strides,
        )   
        self.pre_rvq_transformer = TransformerEncoder(
            embed_size=embedding_dim,
            num_layers=num_transformer_layers,
            max_seq_length=max_seq_length,
            num_heads=num_heads,
        )
        self.rvq = ResidualVectorQuantizer(
            num_codebooks=num_codebooks,
            codebook_size=codebook_size,
            embedding_dim=embedding_dim,
        )   
        self.output_layer = nn.Linear(embedding_dim, vocab_size)
        
    def forward(self, x: torch.Tensor):           
        if x.dim() == 2:
            x = x.unsqueeze(1)   
        x = self.downsampling_network(x)
        x = self.pre_rvq_transformer(x)
        x, vq_loss = self.rvq(x)
        x = self.output_layer(x) 
        log_probs = torch.nn.functional.log_softmax(x, dim=-1)  
        return log_probs, vq_loss                       
    
    def save(self, path: str):
        print("Saving model to", path)
        torch.save({"model": self.state_dict(), "options": self.options}, path)

    @staticmethod
    def load(path: str, map_location: str | torch.device | None = None):
        print("Loading model from", path)
        checkpoint = torch.load(path, map_location=map_location)
        model = TranscribeModel(**checkpoint["options"])
        model.load_state_dict(checkpoint["model"])
        return model