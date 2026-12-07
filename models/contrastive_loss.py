import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
class ContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07, noise_text_ratio=0.0, normalize=False):
        super(ContrastiveLoss, self).__init__()
        self.temperature = temperature
        self.noise_text_ratio = noise_text_ratio
        self.normalize = normalize




    def forward(self, patch_embedding, img_embedding, gt_text_embedding_map, noise_text_embeddings, gt_density):
        """
        Args:
            patch_embedding: (B, N, D) embedding of a square grid of image patches
            img_embedding: (B, 1, 512) embedding of image feature
            text_embedding: (B, 1, 512), ground truth text embedding
            noise_text_embeddings: (N, 1, 512), noise text embeddings
            gt_density: (B, 384, 384), ground truth density map
        """
        num_patches = patch_embedding.shape[1]
        grid = math.isqrt(num_patches)
        if grid * grid != num_patches:
            raise ValueError("The contrastive loss expects a square patch grid")
        gt_density = F.interpolate(gt_density.unsqueeze(1), size=(16 * grid, 16 * grid), mode="nearest")
        pos_mask = F.max_pool2d(gt_density, kernel_size=16, stride=16).squeeze(1) > 0
        text = gt_text_embedding_map.unsqueeze(1)
        patches = patch_embedding.reshape(patch_embedding.shape[0], grid, grid, patch_embedding.shape[-1])
        sim_map = F.cosine_similarity(patches, text, dim=-1)
        n_pos = torch.sum(pos_mask, dim=(1, 2)) # (B) how many positive samples in each batch
        # if n_pos == 0, set to 1 to avoid nan
        n_pos = torch.where(n_pos == 0, torch.ones_like(n_pos), n_pos)
        #infoNCE 

        sim_map = torch.exp(sim_map / self.temperature)
        pos_sum = torch.sum(torch.where(pos_mask, sim_map, torch.zeros_like(sim_map)), dim=(1, 2)) + 1e-5
        neg_sum = torch.sum(torch.where(~pos_mask, sim_map, torch.zeros_like(sim_map)), dim=(1, 2)) + 1e-5

        loss = -torch.log(pos_sum / (pos_sum + neg_sum))
        if self.normalize:
            loss = loss / n_pos            
        return loss.mean()
