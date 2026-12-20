"""RadGaze GCN on a pViG-Ti backbone: kNN graph construction, positional embeddings, GCN model."""

import math
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import torch.nn as nn
from timm.layers import DropPath


# ====================================================================================================
# kNeighbour
# ====================================================================================================
# 2022.06.17-Changed for building ViG model
#            Huawei Technologies Co., Ltd. <foss@huawei.com>


def pairwise_distance(x):
    """
    Compute pairwise distance of a point cloud.
    Args:
        x: tensor (batch_size, num_points, num_dims)
    Returns:
        pairwise distance: (batch_size, num_points, num_points)
    """
    with torch.no_grad():
        x_inner = -2*torch.matmul(x, x.transpose(2, 1))
        x_square = torch.sum(torch.mul(x, x), dim=-1, keepdim=True)
        return x_square + x_inner + x_square.transpose(2, 1)


def part_pairwise_distance(x, start_idx=0, end_idx=1):
    """
    Compute pairwise distance of a point cloud.
    Args:
        x: tensor (batch_size, num_points, num_dims)
    Returns:
        pairwise distance: (batch_size, num_points, num_points)
    """
    with torch.no_grad():
        x_part = x[:, start_idx:end_idx]
        x_square_part = torch.sum(torch.mul(x_part, x_part), dim=-1, keepdim=True)
        x_inner = -2*torch.matmul(x_part, x.transpose(2, 1))
        x_square = torch.sum(torch.mul(x, x), dim=-1, keepdim=True)
        return x_square_part + x_inner + x_square.transpose(2, 1)


def xy_pairwise_distance(x, y):
    """
    Compute pairwise distance of a point cloud.
    Args:
        x: tensor (batch_size, num_points, num_dims)
    Returns:
        pairwise distance: (batch_size, num_points, num_points)
    """
    with torch.no_grad():
        xy_inner = -2*torch.matmul(x, y.transpose(2, 1))
        x_square = torch.sum(torch.mul(x, x), dim=-1, keepdim=True)
        y_square = torch.sum(torch.mul(y, y), dim=-1, keepdim=True)
        return x_square + xy_inner + y_square.transpose(2, 1)


def dense_knn_matrix(x, k=16, relative_pos=None):
    """Get KNN based on the pairwise distance.
    Args:
        x: (batch_size, num_dims, num_points, 1)
        k: int
    Returns:
        nearest neighbors: (batch_size, num_points, k) (batch_size, num_points, k)
    """
    with torch.no_grad():
        x = x.transpose(2, 1).squeeze(-1)
        batch_size, n_points, n_dims = x.shape
        ### memory efficient implementation ###
        n_part = 10000
        if n_points > n_part:
            nn_idx_list = []
            groups = math.ceil(n_points / n_part)
            for i in range(groups):
                start_idx = n_part * i
                end_idx = min(n_points, n_part * (i + 1))
                dist = part_pairwise_distance(x.detach(), start_idx, end_idx)
                if relative_pos is not None:
                    dist += relative_pos[:, start_idx:end_idx]
                _, nn_idx_part = torch.topk(-dist, k=k)
                nn_idx_list += [nn_idx_part]
            nn_idx = torch.cat(nn_idx_list, dim=1)
        else:
            dist = pairwise_distance(x.detach())
            if relative_pos is not None:
                dist += relative_pos
            _, nn_idx = torch.topk(-dist, k=k) # b, n, k
        ######
        center_idx = torch.arange(0, n_points, device=x.device).repeat(batch_size, k, 1).transpose(2, 1)
    return torch.stack((nn_idx, center_idx), dim=0)


def xy_dense_knn_matrix(x, y, k=16, relative_pos=None):
    """Get KNN based on the pairwise distance.
    Args:
        x: (batch_size, num_dims, num_points, 1)
        k: int
    Returns:
        nearest neighbors: (batch_size, num_points, k) (batch_size, num_points, k)
    """
    with torch.no_grad():
        x = x.transpose(2, 1).squeeze(-1)
        y = y.transpose(2, 1).squeeze(-1)
        batch_size, n_points, n_dims = x.shape
        dist = xy_pairwise_distance(x.detach(), y.detach())
        if relative_pos is not None:
            dist += relative_pos
        _, nn_idx = torch.topk(-dist, k=k)
        center_idx = torch.arange(0, n_points, device=x.device).repeat(batch_size, k, 1).transpose(2, 1)
    return torch.stack((nn_idx, center_idx), dim=0)


class DenseDilated(nn.Module):
    """
    Find dilated neighbor from neighbor list

    edge_index: (2, batch_size, num_points, k)
    """
    def __init__(self, k=9, dilation=1, stochastic=False, epsilon=0.0):
        super(DenseDilated, self).__init__()
        self.dilation = dilation
        self.stochastic = stochastic
        self.epsilon = epsilon
        self.k = k

    def forward(self, edge_index):
        if self.stochastic:
            if torch.rand(1) < self.epsilon and self.training:
                num = self.k * self.dilation
                randnum = torch.randperm(num)[:self.k]
                edge_index = edge_index[:, :, :, randnum]
            else:
                edge_index = edge_index[:, :, :, ::self.dilation]
        else:
            edge_index = edge_index[:, :, :, ::self.dilation]
        return edge_index


class DenseDilatedKnnGraph(nn.Module):
    """
    Find the neighbors' indices based on dilated knn
    """
    def __init__(self, k=9, dilation=1, stochastic=False, epsilon=0.0):
        super(DenseDilatedKnnGraph, self).__init__()
        self.dilation = dilation
        self.stochastic = stochastic
        self.epsilon = epsilon
        self.k = k
        self._dilated = DenseDilated(k, dilation, stochastic, epsilon)

    def forward(self, x, y=None, relative_pos=None):
        if y is not None:
            #### normalize
            x = F.normalize(x, p=2.0, dim=1)
            y = F.normalize(y, p=2.0, dim=1)
            ####
            edge_index = xy_dense_knn_matrix(x, y, self.k * self.dilation, relative_pos)
        else:
            #### normalize
            x = F.normalize(x, p=2.0, dim=1)
            ####
            edge_index = dense_knn_matrix(x, self.k * self.dilation, relative_pos)
        return self._dilated(edge_index)
    


# ====================================================================================================
# pos_embedding
# ====================================================================================================
# 2022.06.17-Changed for building ViG model
#            Huawei Technologies Co., Ltd. <foss@huawei.com>
# modified from https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# Position embedding utils
# --------------------------------------------------------


# import torch

# --------------------------------------------------------
# relative position embedding
# References: https://arxiv.org/abs/2009.13658
# --------------------------------------------------------
def get_2d_relative_pos_embed(embed_dim, grid_size):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, grid_size*grid_size]
    """
    pos_embed = get_2d_sincos_pos_embed(embed_dim, grid_size)
    relative_pos = 2 * np.matmul(pos_embed, pos_embed.transpose()) / pos_embed.shape[1]
    return relative_pos


# --------------------------------------------------------
# 2D sine-cosine position embedding
# References:
# Transformer: https://github.com/tensorflow/models/blob/master/official/nlp/transformer/model_utils.py
# MoCo v3: https://github.com/facebookresearch/moco-v3
# --------------------------------------------------------
def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


# ====================================================================================================
# gcn
# ====================================================================================================
# RadGaze-LLM GCN on a Pyramid-ViG-Ti backbone.
#
# Node features : x_f = concat(x^(I), x^(G)) + x^(P)  -> 1x1 fuse -> graph nodes (56x56 overlapping patches)
# Edges         : dynamic dilated kNN (k=9) as in Vision GNN [11]
# Block (graph) : Y = Psi2(Phi(Psi1(X))) + X          Phi = max-relative graph conv
# Block (GAT)   : Z = Psi4(phi(Psi3(Y))) + Y          phi = GATv2 layer on the same kNN graph
# Attn head     : A = P(Psi3(Y)) + Psi4(phi(Psi3(Y))) + Z  (last block; P aligns channels)
# Heads         : classification head on pooled Z; attention head on A -> aux logits; Grad-CAM(A) -> VAM
# Pretrained pViG-Ti weights load into stem / Psi1 / Phi / Psi2 / Psi3 / Psi4 / prediction.
def act_layer(act):
    return {"gelu": nn.GELU(), "relu": nn.ReLU()}[act]


def batched_index_select(x, idx):
    """x: B,C,Nr,1 ; idx: B,N,k -> B,C,N,k"""
    B, C, Nr = x.shape[:3]
    _, N, k = idx.shape
    idx = (idx + torch.arange(B, device=idx.device).view(-1, 1, 1) * Nr).reshape(-1)
    feat = x.transpose(2, 1).reshape(B * Nr, -1)[idx, :]
    return feat.view(B, N, k, C).permute(0, 3, 1, 2).contiguous()


class BasicConv(nn.Sequential):
    def __init__(self, cin, cout, act="gelu"):
        super().__init__(nn.Conv2d(cin, cout, 1, bias=True, groups=4), nn.BatchNorm2d(cout), act_layer(act))


class MRConv2d(nn.Module):
    """Max-relative graph convolution (Phi)."""
    def __init__(self, cin, cout, act="gelu"):
        super().__init__()
        self.nn = BasicConv(cin * 2, cout, act)

    def forward(self, x, edge_index, y=None):
        x_i = batched_index_select(x, edge_index[1])
        x_j = batched_index_select(y if y is not None else x, edge_index[0])
        x_j, _ = torch.max(x_j - x_i, -1, keepdim=True)
        b, c, n, _ = x.shape
        return self.nn(torch.cat([x.unsqueeze(2), x_j.unsqueeze(2)], 2).reshape(b, 2 * c, n, 1))


class GraphConvWrap(nn.Module):  # keeps pretrained key names: graph_conv.gconv.nn.*
    def __init__(self, cin, cout, k, d, act):
        super().__init__()
        self.gconv = MRConv2d(cin, cout, act)
        self.knn = DenseDilatedKnnGraph(k, d, False, 0.0)


class GATv2Dense(nn.Module):
    """phi: multi-head GATv2 attention over each node's kNN neighbours (dense, batched).
    Returned as a residual h + out_proj(attn(h)) with zero-initialised out_proj (preserves pretrained FFN at init)."""
    def __init__(self, dim, heads=4, neg_slope=0.2):
        super().__init__()
        self.h = heads
        self.w_dst = nn.Conv2d(dim, dim, 1, bias=False)
        self.w_src = nn.Conv2d(dim, dim, 1, bias=False)
        self.att = nn.Parameter(torch.randn(1, heads, dim // heads, 1, 1) * (dim // heads) ** -0.5)
        self.lrelu = nn.LeakyReLU(neg_slope)
        self.out_proj = nn.Conv2d(dim, dim, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, h, edge_index, r):
        B, D, H, W = h.shape
        x = h.reshape(B, D, -1, 1)
        y = F.avg_pool2d(h, r, r).reshape(B, D, -1, 1) if r > 1 else x
        hi = self.w_dst(x)                                           # B,D,N,1
        hj_src = self.w_src(y)
        hj = batched_index_select(hj_src, edge_index[0])             # B,D,N,k
        e = self.lrelu(hi + hj).view(B, self.h, D // self.h, hj.shape[2], hj.shape[3])
        e = (e * self.att).sum(2)                                    # B,heads,N,k
        a = torch.softmax(e, -1).unsqueeze(2)                        # B,heads,1,N,k
        vj = batched_index_select(y, edge_index[0]).view(B, self.h, D // self.h, hj.shape[2], hj.shape[3])
        out = (a * vj).sum(-1).reshape(B, D, H, W)
        return h + self.out_proj(out)


class Grapher(nn.Module):
    """Y = Psi2(Phi(Psi1(X))) + X ; also returns the kNN edge_index for reuse by the GAT."""
    def __init__(self, c, k, d, act, r, n, drop_path):
        super().__init__()
        self.r = r
        self.n = n
        self.fc1 = nn.Sequential(nn.Conv2d(c, c, 1), nn.BatchNorm2d(c))
        self.graph_conv = GraphConvWrap(c, 2 * c, k, d, act)
        self.fc2 = nn.Sequential(nn.Conv2d(2 * c, c, 1), nn.BatchNorm2d(c))
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        rp = torch.from_numpy(np.float32(get_2d_relative_pos_embed(c, int(n ** 0.5)))).unsqueeze(0).unsqueeze(1)
        rp = F.interpolate(rp, size=(n, n // (r * r)), mode="bicubic", align_corners=False)
        self.relative_pos = nn.Parameter(-rp.squeeze(1), requires_grad=False)

    def forward(self, x):
        tmp = x
        x = self.fc1(x)
        B, C, H, W = x.shape
        y = F.avg_pool2d(x, self.r, self.r).reshape(B, C, -1, 1).contiguous() if self.r > 1 else None
        xf = x.reshape(B, C, -1, 1).contiguous()
        edge_index = self.graph_conv.knn(xf, y, self.relative_pos)
        x = self.graph_conv.gconv(xf, edge_index, y).reshape(B, -1, H, W)
        return self.drop_path(self.fc2(x)) + tmp, edge_index


class FFNGAT(nn.Module):
    """Z = Psi4(phi(Psi3(Y))) + Y, Psi3/Psi4 initialised from pViG FFN fc1/fc2."""
    def __init__(self, c, hidden, act, r, drop_path, heads=4):
        super().__init__()
        self.r = r
        self.fc1 = nn.Sequential(nn.Conv2d(c, hidden, 1), nn.BatchNorm2d(hidden))
        self.act = act_layer(act)
        self.gat = GATv2Dense(hidden, heads)
        self.fc2 = nn.Sequential(nn.Conv2d(hidden, c, 1), nn.BatchNorm2d(c))
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, y, edge_index):
        h3 = self.act(self.fc1(y))                 # Psi3(Y)  (FC + BN + act)
        h4 = self.fc2(self.gat(h3, edge_index, self.r))   # Psi4(phi(Psi3(Y)))
        return self.drop_path(h4) + y, h3, h4


class Block(nn.Module):
    def __init__(self, c, k, d, act, r, n, dp):
        super().__init__()
        self.grapher = Grapher(c, k, d, act, r, n, dp)
        self.ffn = FFNGAT(c, 4 * c, act, r, dp)

    def forward(self, x):
        y, ei = self.grapher(x)
        z, h3, h4 = self.ffn(y, ei)
        return z, (y, h3, h4)


class Stem(nn.Module):
    def __init__(self, in_dim, out_dim, act="gelu"):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(in_dim, out_dim // 2, 3, 2, 1), nn.BatchNorm2d(out_dim // 2), act_layer(act),
            nn.Conv2d(out_dim // 2, out_dim, 3, 2, 1), nn.BatchNorm2d(out_dim), act_layer(act),
            nn.Conv2d(out_dim, out_dim, 3, 1, 1), nn.BatchNorm2d(out_dim))

    def forward(self, x):
        return self.convs(x)


class RadGazeGCN(nn.Module):
    def __init__(self, n_classes=3, k=9, act="gelu", blocks=(2, 2, 6, 2), channels=(48, 96, 240, 384),
                 img_size=224, drop_path=0.1, dropout=0.2, gaze_dropout=0.5, use_gaze=True, gaze_mode="concat"):
        super().__init__()
        self.gaze_dropout, self.use_gaze, self.gaze_mode = gaze_dropout, use_gaze, gaze_mode
        c0 = channels[0]
        self.stem = Stem(3, c0, act)                          # x^(I): overlapping conv patches
        if gaze_mode == "concat":
            self.gaze_stem = Stem(1, c0, act)                  # x^(G): patch-level VAM embedding
            self.pos_embed = nn.Parameter(torch.zeros(1, 2 * c0, img_size // 4, img_size // 4))  # x^(P)
            self.fuse = nn.Sequential(nn.Conv2d(2 * c0, c0, 1), nn.BatchNorm2d(c0))
        else:  # RET-GNN: per-node gaze intensity (56x56) added via BatchNorm to stem + pos-embed
            self.pos_embed = nn.Parameter(torch.zeros(1, c0, img_size // 4, img_size // 4))
            self.b1 = nn.BatchNorm2d(1)
        nb = sum(blocks)
        dpr = torch.linspace(0, drop_path, nb).tolist()
        max_dil = 49 // k
        reduce = [4, 2, 1, 1]
        HW = (img_size // 4) ** 2
        self.backbone = nn.ModuleList()
        idx = 0
        for i, nbk in enumerate(blocks):
            if i > 0:
                self.backbone.append(nn.Sequential(nn.Conv2d(channels[i - 1], channels[i], 3, 2, 1),
                                                   nn.BatchNorm2d(channels[i])))
                HW //= 4
            for _ in range(nbk):
                self.backbone.append(Block(channels[i], k, min(idx // 4 + 1, max_dil), act, reduce[i], HW, dpr[idx]))
                idx += 1
        cl = channels[-1]
        self.prediction = nn.Sequential(nn.Conv2d(cl, 1024, 1), nn.BatchNorm2d(1024), act_layer(act),
                                        nn.Dropout(dropout), nn.Conv2d(1024, n_classes, 1))
        self.attn_proj = nn.Sequential(nn.Conv2d(4 * cl, cl, 1), nn.BatchNorm2d(cl))   # P: Psi3(Y) -> C
        self.attention_head = nn.Sequential(nn.Conv2d(cl, 256, 1), nn.BatchNorm2d(256), act_layer(act),
                                            nn.Conv2d(256, n_classes, 1))

    # ------------------------------------------------------------------ pretrained weights
    def load_pvig(self, path):
        sd = torch.load(path, map_location="cpu")
        sd = sd.get("state_dict", sd)
        new = {}
        for k, v in sd.items():
            if k.startswith("prediction.4"):
                continue
            parts = k.split(".")
            if parts[0] == "backbone":
                i = parts[1]
                if len(parts) > 2 and parts[2] in ("0", "1") and not isinstance(self.backbone[int(i)], nn.Sequential):
                    sub = "grapher" if parts[2] == "0" else "ffn"
                    k = ".".join(["backbone", i, sub] + parts[3:])
                elif isinstance(self.backbone[int(i)], nn.Sequential):  # downsample: backbone.i.conv.* -> backbone.i.*
                    k = ".".join(["backbone", i] + parts[3:])
            new[k] = v
        own = self.state_dict()
        ok = {k: v for k, v in new.items() if k in own and own[k].shape == v.shape}
        self.load_state_dict(ok, strict=False)
        return len(ok), len(own)

    # ------------------------------------------------------------------ forward
    def forward(self, img, gaze=None):
        """img: B,3,224,224 ; gaze: concat mode B,1,224,224 / add mode B,56,56 in [0,1]; None = null gaze."""
        B = img.shape[0]
        gshape = (B, 1, *img.shape[-2:]) if self.gaze_mode == "concat" else (B, 56, 56)
        if gaze is None or not self.use_gaze:
            gaze = torch.zeros(gshape, device=img.device, dtype=img.dtype)
        elif self.training and self.gaze_dropout > 0:
            keep = (torch.rand(B, *([1] * (gaze.dim() - 1)), device=img.device) > self.gaze_dropout).to(gaze.dtype)
            gaze = gaze * keep
        if self.gaze_mode == "concat":
            x = self.fuse(torch.cat([self.stem(img), self.gaze_stem(gaze)], 1) + self.pos_embed)
        else:
            x = self.stem(img) + self.pos_embed + self.b1(gaze.unsqueeze(1))
        aux = None
        for m in self.backbone:
            if isinstance(m, Block):
                x, aux = m(x)
            else:
                x = m(x)
        z = x
        y, h3, h4 = aux
        A = self.attn_proj(h3) + h4 + z                       # attention map
        logits = self.prediction(F.adaptive_avg_pool2d(z, 1)).flatten(1)
        att_logits = F.adaptive_avg_pool2d(self.attention_head(A), 1).flatten(1)
        return logits, att_logits, A


def grad_cam(A, att_logits, cls_idx, create_graph=False, out_size=None, fallback=False):
    """Grad-CAM over attention-head features A for class cls_idx (B,). Returns B,1,h,w in [0,1]."""
    score = att_logits.gather(1, cls_idx.view(-1, 1)).sum()
    g = torch.autograd.grad(score, A, create_graph=create_graph, retain_graph=True)[0].float()
    w = g.mean((2, 3), keepdim=True)
    raw = (w * A.float()).sum(1, keepdim=True)
    cam = F.relu(raw)
    if fallback:  # inference only: if ReLU kills the whole map, use the min-max normalised raw map instead
        dead = cam.flatten(1).amax(1) <= 1e-8
        if dead.any():
            cam = torch.where(dead.view(-1, 1, 1, 1), raw, cam)
    if out_size is not None:
        cam = F.interpolate(cam, size=out_size, mode="bilinear", align_corners=False)
    mn = cam.amin((2, 3), keepdim=True)
    mx = cam.amax((2, 3), keepdim=True)
    return (cam - mn) / (mx - mn + 1e-6)


class BoundedLambda(nn.Module):
    """lambda = lo + (hi-lo)*sigmoid(w); initialised at `init`."""
    def __init__(self, lo=0.05, hi=0.5, init=0.3):
        super().__init__()
        self.lo, self.hi = lo, hi
        p = (init - lo) / (hi - lo)
        self.w = nn.Parameter(torch.tensor(float(np.log(p / (1 - p)))))

    def forward(self):
        return self.lo + (self.hi - self.lo) * torch.sigmoid(self.w)
