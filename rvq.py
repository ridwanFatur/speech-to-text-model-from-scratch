import torch
import torch.nn as nn
from vector_quantizer import VectorQuantizer
import config

class ResidualVectorQuantizer(nn.Module):
    def __init__(
		self, 
		num_codebooks: int = config.NUM_CODEBOOKS, 
		codebook_size: int = config.CODEBOOK_SIZE, 
		embedding_dim: int = config.EMBEDDING_DIM, 
		commitment_cost: float = config.COMMITMENT_COST
	):
        super().__init__()
        self.codebooks = nn.ModuleList(
            [
                VectorQuantizer(codebook_size, embedding_dim, commitment_cost)
                for _ in range(num_codebooks)
            ]
        )

    def forward(self, x: torch.Tensor):
        residual = x
        out = torch.zeros_like(x)
        total_loss = 0.0
        
        for codebook in self.codebooks:
            quantized_diff, loss = codebook(residual)
            out = out + quantized_diff
            residual = residual - quantized_diff
            total_loss = total_loss + loss
            
        return out, total_loss


