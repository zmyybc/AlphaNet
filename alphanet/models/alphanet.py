import math
from math import pi
from typing import List, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import Embedding
from torch_geometric.nn.conv import MessagePassing

from alphanet.models.fte import interaction, projection_pair, scalar_channels, vector_message
from alphanet.models.graph import GraphData
from alphanet.models.moment import has_moments, torch_moment
from alphanet.models.phase import continued_phase, envelope, smooth_floor, weight_sum
from alphanet.models.zbl import pair_energy, register_zbl_buffers

try:  # fused Triton ops (phase 3); reference path remains the fallback
    from alphanet import ops as _fused_ops

    if not _fused_ops.is_available():
        _fused_ops = None
except Exception:
    _fused_ops = None


def scatter(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    out: Optional[torch.Tensor] = None,
    dim_size: Optional[int] = None,
    reduce: str = "sum",
) -> torch.Tensor:
    """
    Drop-in replacement for torch_scatter.scatter using native PyTorch functions.
    """
    if out is not None:
        dim_size = out.size(dim)
    else:
        if dim_size is None:
            dim_size = int(index.max()) + 1 if index.numel() > 0 else 0

    out_size = list(src.size())
    out_size[dim] = dim_size

    if index.dim() != src.dim():
        curr_dims = index.dim()
        target_dims = src.dim()
        for _ in range(target_dims - curr_dims):
            index = index.unsqueeze(-1)
        index = index.expand_as(src)

    reduce = reduce.lower()

    if reduce in ["sum", "add"]:
        if out is None:
            out = torch.zeros(out_size, dtype=src.dtype, device=src.device)
        return out.scatter_add_(dim, index, src)

    if reduce == "mean":
        mode = "mean"
        init_val = 0.0
    elif reduce in ["min", "amin"]:
        mode = "amin"
        init_val = float("inf")
    elif reduce in ["max", "amax"]:
        mode = "amax"
        init_val = float("-inf")
    else:
        raise ValueError(f"Unknown reduce mode: {reduce}")

    if out is None:
        out = torch.full(out_size, init_val, dtype=src.dtype, device=src.device)

    out.scatter_reduce_(dim, index, src, reduce=mode, include_self=False)
    return out


class _LayerNorm(nn.LayerNorm):
    """Use elementary operations for arbitrary-order FP64 differentiation.

    Some native LayerNorm backward implementations treat saved statistics
    as constants beyond double backward. Keep the FP32 training kernel
    and state-dict format unchanged. All model sites normalize the last axis.
    """

    def forward(self, x: Tensor) -> Tensor:
        if x.dtype != torch.float64:
            return torch.nn.functional.layer_norm(
                x, self.normalized_shape, self.weight, self.bias, self.eps
            )
        centered = x - x.mean(dim=-1, keepdim=True)
        variance = centered.square().mean(dim=-1, keepdim=True)
        normalized = centered * torch.rsqrt(variance + self.eps)
        if self.weight is not None:
            normalized = normalized * self.weight
        if self.bias is not None:
            normalized = normalized + self.bias
        return normalized


class rbf_emb(nn.Module):
    r_max: float
    prefactor: float

    def __init__(self, num_basis=8, r_max=5.0, trainable=True):
        super(rbf_emb, self).__init__()
        self.trainable = trainable
        self.num_basis = num_basis
        self.r_max = r_max
        self.prefactor = 2.0 / self.r_max

        bessel_weights = torch.linspace(start=1.0, end=num_basis, steps=num_basis) * math.pi
        if self.trainable:
            self.bessel_weights = nn.Parameter(bessel_weights)
        else:
            self.register_buffer("bessel_weights", bessel_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numerator = torch.sin(self.bessel_weights * x.unsqueeze(-1) / self.r_max)
        return self.prefactor * (numerator / x.unsqueeze(-1))


class NeighborEmb(MessagePassing):
    propagate_type = {"x": Tensor, "norm": Tensor}

    def __init__(self, hid_dim: int):
        super(NeighborEmb, self).__init__(aggr="add")
        self.embedding = nn.Embedding(95, hid_dim)
        self.hid_dim = hid_dim
        self.ln_emb = _LayerNorm(hid_dim, elementwise_affine=False)

    def forward(
        self, z: Tensor, s: Tensor, edge_index: Tensor, embs: Tensor, use_fused_ops: bool = False
    ) -> Tensor:
        s_neighbors = self.ln_emb(self.embedding(z))
        if use_fused_ops and _fused_ops is not None and _fused_ops.supports(s_neighbors, embs):
            direction = embs.new_ones((embs.shape[0], 1))
            s_neighbors = _fused_ops.fused_gather_product(
                s_neighbors, embs, direction, edge_index
            ).squeeze(1)
        else:
            s_neighbors = self.propagate(edge_index, x=s_neighbors, norm=embs)
        s = s + s_neighbors
        return s

    def message(self, x_j: Tensor, norm: Tensor) -> Tensor:
        return norm.view(-1, self.hid_dim) * x_j


class S_vector(MessagePassing):
    propagate_type = {"x": Tensor, "norm": Tensor}

    def __init__(self, hid_dim: int):
        super(S_vector, self).__init__(aggr="add")
        self.hid_dim = hid_dim
        self.lin1 = nn.Sequential(
            nn.Linear(hid_dim, hid_dim), _LayerNorm(hid_dim, elementwise_affine=False), nn.SiLU()
        )

    def forward(
        self,
        s: Tensor,
        v: Tensor,
        edge_index: Tensor,
        emb: Tensor,
        use_fused_ops: bool = False,
        transport=None,
    ) -> Tensor:
        s = self.lin1(s)
        if transport is not None:
            source, target = edge_index
            features = self.message(transport(s[source]), emb.unsqueeze(1) * v)
            result = scatter(features, target, dim=0, dim_size=s.size(0))
            return result.view(-1, 3, self.hid_dim)
        if use_fused_ops and _fused_ops is not None and _fused_ops.supports(s, v, emb):
            return _fused_ops.fused_gather_product(s, emb, v.squeeze(-1), edge_index)
        emb = emb.unsqueeze(1) * v
        v = self.propagate(edge_index, x=s, norm=emb)
        return v.view(-1, 3, self.hid_dim)

    def message(self, x_j: Tensor, norm: Tensor) -> Tensor:
        x_j = x_j.unsqueeze(1)
        a = norm.view(-1, 3, self.hid_dim) * x_j
        return a.view(-1, 3 * self.hid_dim)


class EquiMessagePassing(MessagePassing):
    propagate_type = {
        "xh": Tensor,
        "vec": Tensor,
        "rbfh_ij": Tensor,
        "r_ij": Tensor,
        "edge_mask": Optional[Tensor],
    }

    def __init__(
        self,
        hidden_channels,
        num_radial,
        hidden_channels_chi=96,
        head: int = 16,
        chi1: int = 32,
        chi2: int = 8,
        has_dropout_flag: bool = False,
        has_norm_before_flag=True,
        has_norm_after_flag=False,
        complex_type=torch.complex64,
        reduce_mode="sum",
        device=torch.device("cpu"),
        *,
        smooth_angle: bool = False,
        smooth_cutoff: bool = False,
        phase_width: float = 0.0,
        normalized_fte: bool = False,
    ):
        super(EquiMessagePassing, self).__init__(aggr="add", node_dim=0)

        self.device = device
        self.complex_type = complex_type
        self.reduce_mode = reduce_mode
        self.chi1 = chi1
        self.chi2 = chi2
        # smooth_angle carries the message phase as (cos, sin), doubling its width
        self.smooth_angle = smooth_angle
        self.phase_width = phase_width
        self.smooth_cutoff = smooth_cutoff
        self.normalized_fte = normalized_fte
        self.angle_dim = 2 * chi1 if smooth_angle else chi1
        self.head = head
        self.hidden_channels = hidden_channels
        self.hidden_channels_chi = hidden_channels_chi
        self.scale = nn.Linear(self.hidden_channels, self.hidden_channels_chi * 2)
        self.num_radial = num_radial

        self.dir_proj = nn.Sequential(
            nn.Linear(3 * self.hidden_channels + self.num_radial, self.hidden_channels * 3),
            nn.SiLU(inplace=True),
            nn.Linear(self.hidden_channels * 3, self.hidden_channels * 3),
        )

        self.x_proj = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels * 3),
        )
        self.rbf_proj = nn.Linear(num_radial, hidden_channels * 3)
        self.x_layernorm = _LayerNorm(hidden_channels)
        self.diagonal = nn.Sequential(
            nn.Linear(hidden_channels * 3, hidden_channels_chi // 2),
            nn.SiLU(),
            nn.Linear(hidden_channels_chi // 2, self.chi2),
        )
        self.has_dropout_flag = has_dropout_flag
        self.has_norm_before_flag = has_norm_before_flag
        self.has_norm_after_flag = has_norm_after_flag

        if self.has_norm_after_flag:
            self.dx_layer_norm = _LayerNorm(self.angle_dim)
        if self.has_norm_before_flag:
            self.dx_layer_norm = _LayerNorm(self.angle_dim + self.hidden_channels)
        if normalized_fte and (self.has_norm_before_flag or self.has_norm_after_flag):
            # Add one unit to the squared length of the centered message.
            self.dx_layer_norm.eps = 1.0 / self.dx_layer_norm.normalized_shape[0]

        self.dropout = nn.Dropout(p=0.5)
        self.diachi1 = torch.nn.Parameter(torch.randn((self.chi1), device=self.device))
        self.scale2 = nn.Sequential(
            nn.Linear(self.angle_dim, hidden_channels // 2),
        )

        self.kernel_real = torch.nn.Parameter(
            torch.randn((self.head + 1, (self.hidden_channels_chi) // self.head, self.chi2))
        )
        self.kernel_imag = torch.nn.Parameter(
            torch.randn((self.head + 1, (self.hidden_channels_chi) // self.head, self.chi2))
        )

        self.fc_mps = nn.Linear(self.chi1, self.chi1)
        self.fc_dx = nn.Linear(self.chi1, hidden_channels)
        self.dia = nn.Linear(self.chi1, self.chi1)

        self.unitary = torch.nn.Parameter(torch.randn((self.chi1, self.chi1), device=self.device))
        self.activation = nn.SiLU()

        self.inv_sqrt_3 = 1 / math.sqrt(3.0)
        self.inv_sqrt_h = 1 / math.sqrt(hidden_channels)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.x_proj[0].weight)
        self.x_proj[0].bias.data.fill_(0)
        nn.init.xavier_uniform_(self.x_proj[2].weight)
        self.x_proj[2].bias.data.fill_(0)
        nn.init.xavier_uniform_(self.rbf_proj.weight)
        self.rbf_proj.bias.data.fill_(0)
        self.x_layernorm.reset_parameters()

        nn.init.xavier_uniform_(self.dir_proj[0].weight)
        self.dir_proj[0].bias.data.fill_(0)
        nn.init.xavier_uniform_(self.dir_proj[2].weight)
        self.dir_proj[2].bias.data.fill_(0)

    def forward(
        self,
        x: Tensor,
        vec: Tensor,
        edge_index: Tensor,
        edge_rbf: Tensor,
        weight: Tensor,
        edge_vector: Tensor,
        rope: Optional[Tensor] = None,
        edge_mask: Optional[Tensor] = None,
        inference_only: bool = False,
        transport=None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if rope is not None:
            # rope is a real tensor [N, hidden_channels]: first half cos(dx),
            # second half sin(dx). Complex rotation (x_r + i x_i)(c + i s)
            # carried out in real arithmetic (math-equivalent).
            rc, rs = torch.split(rope, [self.hidden_channels // 2, self.hidden_channels // 2], dim=-1)
            xr, xi = torch.split(x, [self.hidden_channels // 2, self.hidden_channels // 2], dim=-1)
            x = torch.cat([xr * rc - xi * rs, xr * rs + xi * rc], dim=-1)

        xh = self.x_proj(self.x_layernorm(x))
        rbfh = self.rbf_proj(edge_rbf)
        weight = self.dir_proj(weight)
        rbfh = rbfh * weight

        if transport is not None:
            source, target = edge_index
            fields = self.message(
                transport(xh[source]), transport(vec[source]), rbfh, edge_vector, edge_mask
            )
            dx, dvec = self.aggregate(fields, target, None, xh.size(0))
        # Fused atan2 requires a binary mask and the original scalar phase.
        elif (
            getattr(self, "use_fused_ops", False)
            and _fused_ops is not None
            and not self.training
            and inference_only
            and self.reduce_mode == "sum"
            and _fused_ops.supports(
                xh,
                vec,
                rbfh,
                edge_vector,
                *self.scale.parameters(),
                *self.diagonal.parameters(),
                self.kernel_real,
                self.kernel_imag,
                self.diachi1,
                *self.dia.parameters(),
                *self.fc_mps.parameters(),
            )
            and (edge_mask is None or _fused_ops.supports(edge_mask))
            and not getattr(self, "smooth_angle", False)
            and not getattr(self, "phase_width", 0.0)
            and not getattr(self, "smooth_cutoff", False)
        ):
            # Fused message+aggregate (inference): per-edge MPS contraction,
            # rank-1 dia, fc_mps, atan2 and the vector message all live in
            # one kernel that accumulates straight into the node outputs —
            # no [E,3H] gathers or [E,3,H] message tensors are materialized.
            dx, dvec = _fused_ops.fused_equi_message(
                self, xh, vec, rbfh, edge_vector, edge_index, edge_mask
            )
        elif (
            getattr(self, "use_fused_ops", False)
            and _fused_ops is not None
            and _fused_ops.supports(xh, vec, rbfh, edge_vector)
            and (edge_mask is None or _fused_ops.supports(edge_mask))
        ):
            source, target = edge_index
            x_edge = (
                xh[:, : self.hidden_channels].index_select(0, source) * rbfh[:, : self.hidden_channels]
            )
            kernel = self._scalar_message(x_edge, rbfh)
            scalar_message = torch.cat([kernel, x_edge], dim=-1)
            if edge_mask is not None:
                scalar_message = scalar_message * edge_mask
            dx = scatter(scalar_message, target, dim=0, dim_size=xh.shape[0], reduce=self.reduce_mode)
            dvec = _fused_ops.fused_vector_message(xh, vec, rbfh, edge_vector, edge_index, edge_mask)
        else:
            dx, dvec = self.propagate(
                edge_index,
                xh=xh,
                vec=vec,
                rbfh_ij=rbfh,
                r_ij=edge_vector,
                edge_mask=edge_mask,
                size=None,
            )

        normalized = getattr(self, "normalized_fte", False)
        if normalized:
            dvec = vector_message(dvec, self.inv_sqrt_h, torch)
        if self.has_norm_before_flag:
            dx = self.dx_layer_norm(dx)

        dx, dy = torch.split(dx, [getattr(self, "angle_dim", self.chi1), self.hidden_channels], dim=-1)

        if normalized and not self.has_norm_before_flag:
            dy = scalar_channels(dy, self.inv_sqrt_h, torch)
        if self.has_norm_after_flag:
            dx = self.dx_layer_norm(dx)

        dx = self.scale2(dx)
        # next-layer rope as a real tensor [N, hidden_channels]:
        # equivalent to complex(cos(dx), sin(dx))
        dx = torch.cat([torch.cos(dx), torch.sin(dx)], dim=-1)

        return dx, dy, dvec

    def _scalar_message(self, x, rbfh_ij):
        # MPS contraction in real arithmetic (math-equivalent rewrite).
        # Original: conv[e,k] = sum_{j,l} cat([ones, phi])[e,j,l] * K[j,l,k]
        # with K = complex(kernel_real, kernel_imag)/sqrt(H/head) of shape
        # [head+1, C, chi2]. The ones row (j=0) contributes the constant bias
        # sum_l K[0,l,k]; the remaining rows form a real/imag GEMM pair over
        # the flattened (j,l) axis, so no [E, head+1, C, chi2] tensor is built.
        C = self.hidden_channels_chi // self.head
        qr, qi = torch.split(self.scale(x), self.hidden_channels_chi, dim=-1)
        if self.has_dropout_flag:
            qr = self.dropout(qr)
            qi = self.dropout(qi)

        norm_factor = math.sqrt(self.hidden_channels // self.head)
        Kr = (self.kernel_real / norm_factor).reshape(-1, self.chi2)
        Ki = (self.kernel_imag / norm_factor).reshape(-1, self.chi2)
        conv_r = torch.matmul(qr, Kr[C:]) - torch.matmul(qi, Ki[C:]) + Kr[:C].sum(0)
        conv_i = torch.matmul(qr, Ki[C:]) + torch.matmul(qi, Kr[C:]) + Ki[:C].sum(0)

        # dia(b) with b[e,k,l] = a[e,k]*diachi1[l] + 1 has an exact rank-1
        # form: dia[e,k,m] = a[e,k]*u[m] + v[m], u = W@diachi1, v = W@1 + bias
        # (u, v are edge-independent), so einsum('ik,ikl->il', conv, dia)
        # collapses to two per-edge reductions and an outer product.
        a = self.activation(self.diagonal(rbfh_ij))
        u = torch.matmul(self.dia.weight, self.diachi1)
        v = self.dia.weight.sum(1) + self.dia.bias
        ker_r = (conv_r * a).sum(-1, keepdim=True) * u + conv_r.sum(-1, keepdim=True) * v
        ker_i = (conv_i * a).sum(-1, keepdim=True) * u + conv_i.sum(-1, keepdim=True) * v

        fr = self.fc_mps(ker_r)
        fi = self.fc_mps(ker_i)
        if getattr(self, "smooth_angle", False):
            # (cos, sin) of the phase: continuous where atan2 jumps by 2*pi (negative real axis)
            inv_r = torch.rsqrt(fr * fr + fi * fi + 1e-12)
            kernel = torch.cat([fr * inv_r, fi * inv_r], dim=-1)
        elif getattr(self, "phase_width", 0.0):
            kernel = continued_phase(fi, fr, self.phase_width, torch, getattr(self, "cinf", False))
        else:
            # angle(complex(fc(re), fc(im))) == atan2(fc(im), fc(re))
            kernel = torch.atan2(fi, fr)
        return kernel

    def message(self, xh_j, vec_j, rbfh_ij, r_ij, edge_mask: Optional[Tensor] = None):
        x, xh2, xh3 = torch.split(xh_j * rbfh_ij, self.hidden_channels, dim=-1)
        xh2 = xh2 * self.inv_sqrt_3
        kernel = self._scalar_message(x, rbfh_ij)
        agg = torch.cat([kernel, x], dim=-1)
        vec = vec_j * xh2.unsqueeze(1) + xh3.unsqueeze(1) * r_ij.unsqueeze(2)
        vec = vec * self.inv_sqrt_h

        if edge_mask is not None:
            # Per-edge message weight [E, 1]. Static-shape mode: rbf_proj/dir_proj/scale/fc_mps carry biases,
            # so out-of-cutoff edges produce nonzero messages; the 0/1 mask zeroes them (exactly reproduces the
            # hard edge filtering). With smooth_cutoff the weight is the cosine envelope (already masked).
            agg = agg * edge_mask
            vec = vec * edge_mask.unsqueeze(-1)

        return agg, vec

    def aggregate(
        self,
        features: Tuple[torch.Tensor, torch.Tensor],
        index: torch.Tensor,
        ptr: Optional[torch.Tensor],
        dim_size: Optional[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, vec = features
        x = scatter(x, index, dim=self.node_dim, dim_size=dim_size, reduce=self.reduce_mode)
        vec = scatter(vec, index, dim=self.node_dim, dim_size=dim_size, reduce="sum")
        return x, vec

    def update(self, inputs: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        return inputs


class FTE(nn.Module):
    def __init__(self, hidden_channels, normalized_fte=False):
        super().__init__()
        self.hidden_channels = hidden_channels

        self.normalized_fte = normalized_fte
        self.vec_proj = nn.Linear(hidden_channels, hidden_channels * 2, bias=False)
        self.act = nn.SiLU()
        self.xvec_proj = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels * 3),
        )

        self.inv_sqrt_2 = 1 / math.sqrt(2.0)
        self.inv_sqrt_h = 1 / math.sqrt(hidden_channels)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.vec_proj.weight)
        nn.init.xavier_uniform_(self.xvec_proj[0].weight)
        self.xvec_proj[0].bias.data.fill_(0)
        nn.init.xavier_uniform_(self.xvec_proj[2].weight)
        self.xvec_proj[2].bias.data.fill_(0)

    def forward(self, x, vec):
        vec = self.vec_proj(vec)
        vec1, vec2 = torch.split(vec, self.hidden_channels, dim=-1)

        normalized = getattr(self, "normalized_fte", False)
        if normalized:
            vec1, vec2 = projection_pair(vec1, vec2, self.inv_sqrt_h, torch)
        scalar = torch.sum(vec1**2, dim=-2)
        x_vec_h = self.xvec_proj(torch.cat([x, scalar], dim=-1))
        xvec1, xvec2, xvec3 = torch.split(x_vec_h, self.hidden_channels, dim=-1)

        if normalized:
            return interaction(xvec1 + xvec2, xvec3, vec1, vec2, self.inv_sqrt_h, torch)
        vec_dot = (vec1 * vec2).sum(dim=1) * self.inv_sqrt_h
        dx = xvec1 + xvec2 + vec_dot
        dx = dx * self.inv_sqrt_2

        dvec = xvec3.unsqueeze(1) * vec2
        return dx, dvec


class AlphaNet(nn.Module):
    def __init__(self, config, device=torch.device("cpu")):
        super(AlphaNet, self).__init__()

        self.device = device
        self.complex_type = torch.complex64 if config.dtype == "32" else torch.complex128
        self.eps = 1e-9
        self.num_layers = config.num_layers
        self.hidden_channels = config.hidden_channels
        self.a = nn.Parameter(torch.ones(108) * config.a)
        self.b = nn.Parameter(torch.ones(108) * config.b)
        self.cutoff = config.cutoff
        self.readout = config.readout
        self.chi1 = config.main_chi1
        # getattr: configs pickled before these options existed lack the fields
        self.smooth_angle = bool(getattr(config, "smooth_angle", False))
        self.phase_width = getattr(config, "phase_width", 0.0)
        self.cinf = getattr(config, "cinf", False)
        self.normalized_fte = getattr(config, "normalized_fte", False)
        self.moment_strength = getattr(config, "moment_strength", 0.0)
        self.moment_l3 = getattr(config, "moment_l3", 0.0)
        self.moment_l4 = getattr(config, "moment_l4", 0.0)
        self.smooth_cutoff = bool(getattr(config, "smooth_cutoff", False))
        if self.smooth_cutoff and config.reduce_mode != "sum":
            # with mean/min/max aggregation a zero-weight message still changes the result
            raise ValueError("smooth_cutoff requires reduce_mode='sum'")

        self.use_sigmoid = config.use_sigmoid
        self.num_targets = config.output_dim if config.output_dim != 0 else 1
        self.compute_forces = config.compute_forces
        self.compute_stress = config.compute_stress

        # Same-dtype kernels; scalarization supports force/stress training.
        self.use_fused_ops = bool(getattr(config, "use_fused_ops", False))

        self.z_emb_ln = _LayerNorm(config.hidden_channels, elementwise_affine=False)
        self.z_emb = Embedding(95, config.hidden_channels)
        self.kernel1 = torch.nn.Parameter(
            torch.randn((config.hidden_channels, self.chi1 * 2), device=self.device)
        )
        self.radial_emb = rbf_emb(config.num_radial, config.cutoff)
        self.radial_lin = nn.Sequential(
            nn.Linear(config.num_radial, config.hidden_channels),
            nn.SiLU(inplace=True),
            nn.Linear(config.hidden_channels, config.hidden_channels),
        )
        self.pi = pi
        self.neighbor_emb = NeighborEmb(config.hidden_channels)
        self.S_vector = S_vector(config.hidden_channels)
        self.lin = nn.Sequential(
            nn.Linear(3, config.hidden_channels // 4),
            nn.SiLU(inplace=True),
            nn.Linear(config.hidden_channels // 4, 1),
        )

        self.message_layers = nn.ModuleList()
        self.FTEs = nn.ModuleList()
        self.kernels_real = []
        self.kernels_imag = []
        self.apply_zbl = bool(getattr(config, "apply_zbl", False))
        self.zbl = config.zbl or self.apply_zbl
        if self.apply_zbl and (
            self.readout != "sum" or self.use_sigmoid or self.num_targets != 1 or self.cutoff < 1.0
        ):
            raise ValueError("apply_zbl needs additive single-target energies and cutoff >= 1 Å")
        if self.zbl:
            register_zbl_buffers(self, config)

        for _ in range(config.num_layers):
            self.message_layers.append(
                EquiMessagePassing(
                    hidden_channels=config.hidden_channels,
                    num_radial=config.num_radial,
                    head=config.head,
                    chi2=config.chi2,
                    chi1=config.mp_chi1,
                    has_dropout_flag=config.has_dropout_flag,
                    has_norm_before_flag=config.has_norm_before_flag,
                    has_norm_after_flag=config.has_norm_after_flag,
                    hidden_channels_chi=config.hidden_channels_chi,
                    complex_type=self.complex_type,
                    device=device,
                    reduce_mode=config.reduce_mode,
                    smooth_angle=self.smooth_angle,
                    phase_width=getattr(config, "phase_width", 0.0),
                    smooth_cutoff=self.smooth_cutoff,
                    normalized_fte=self.normalized_fte,
                )
            )
            self.message_layers[-1].use_fused_ops = self.use_fused_ops
            self.message_layers[-1].cinf = self.cinf
            self.FTEs.append(FTE(config.hidden_channels, self.normalized_fte))
            self.FTEs[-1].phase_width = self.phase_width
            self.FTEs[-1].cinf = self.cinf

            kernel_real = torch.randn((config.hidden_channels, self.chi1, self.chi1))
            kernel_imag = torch.randn((config.hidden_channels, self.chi1, self.chi1))
            self.kernels_real.append(kernel_real)
            self.kernels_imag.append(kernel_imag)

        self.kernels_real = torch.nn.Parameter(torch.stack(self.kernels_real))
        self.kernels_imag = torch.nn.Parameter(torch.stack(self.kernels_imag))
        self.last_layer = nn.Linear(config.hidden_channels, self.num_targets)
        self.last_layer_quantum = nn.Linear(self.chi1 * 2, self.num_targets)

        self.inv_sqrt_2 = 1 / math.sqrt(2.0)
        self.reset_parameters()

    def reset_parameters(self):
        self.z_emb.reset_parameters()
        for layer in self.message_layers:
            layer.reset_parameters()
        for layer in self.FTEs:
            layer.reset_parameters()
        self.last_layer.reset_parameters()

        for layer in self.radial_lin:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        for layer in self.lin:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()

    def forward(
        self,
        data: GraphData,
        prefix: str,
        compute_forces: Optional[bool] = None,
        compute_stress: Optional[bool] = None,
        return_atom_energy: bool = False,
        transport=None,
    ):
        # Harmonic response shifts the sender to its periodic image.
        # Edge vectors already include the displacement of that image.
        if transport is not None and getattr(self, "use_fused_ops", False):
            raise ValueError("Use unfused operations for harmonic response")
        compute_forces = self.compute_forces if compute_forces is None else compute_forces
        compute_stress = self.compute_stress if compute_stress is None else compute_stress
        pos = data.pos
        batch = data.batch
        z = data.z.long()
        edge_index = data.edge_index
        vecs = data.edge_vec

        edge_mask = data.edge_mask

        if edge_mask is not None:
            # Mask before taking a norm. Post-masking norm(0) alone leaves
            # a singular Hessian in double backward through padded edges.
            valid = edge_mask.reshape(-1, 1) > 0
            safe_vecs = torch.where(valid, vecs, torch.ones_like(vecs))
            dist = torch.linalg.norm(safe_vecs, dim=1)
            dist = torch.where(valid.squeeze(-1), dist, torch.ones_like(dist))
        else:
            dist = torch.linalg.norm(vecs, dim=1)
        z_emb = self.z_emb_ln(self.z_emb(z))
        radial_emb = self.radial_emb(dist)
        radial_hidden = self.radial_lin(radial_emb)
        width = getattr(self, "phase_width", 0.0)
        cinf = getattr(self, "cinf", False)
        rbounds = envelope(dist, self.cutoff, width, torch, cinf)
        if edge_mask is not None:
            # The cosine would rise again beyond the cutoff. On a static
            # neighbor list a mask restores the exact
            # hard-filtered value (zero). NeighborEmb/S_vector messages are
            # proportional to radial_hidden and therefore vanish automatically.
            rbounds = rbounds * edge_mask.squeeze(-1)
        radial_hidden = rbounds.unsqueeze(-1) * radial_hidden

        s = self.neighbor_emb(
            z, z_emb, edge_index, radial_hidden, getattr(self, "use_fused_ops", False)
        )
        vec = s.new_zeros(s.size(0), 3, s.size(1))

        j = edge_index[0]
        i = edge_index[1]
        edge_diff = vecs
        edge_diff = edge_diff / (dist.unsqueeze(1) + self.eps)

        smooth_cutoff = getattr(
            self, "smooth_cutoff", False
        )  # absent in models pickled before this option
        if smooth_cutoff:
            # Envelope-weighted mean (rbounds is already masked): a neighbour at the cutoff has zero weight,
            # so the frames of the other edges change continuously as it enters or leaves the cutoff sphere.
            w = rbounds.unsqueeze(-1)
            vec_sum = scatter(vecs * w, i, dim=0, dim_size=s.size(0), reduce="sum")
            w_sum = weight_sum(
                scatter(w, i, dim=0, dim_size=s.size(0), reduce="sum"), self.eps, width, torch, cinf
            )
            edge_vec_mean = vec_sum / w_sum
        elif edge_mask is not None:
            # Masked mean over valid edges only — skin edges must not pollute
            # the local frames. dim_size is passed explicitly so no GPU->CPU
            # sync happens (CUDA-graph capturable); rows beyond max(i) are
            # zero and never gathered.
            vec_sum = scatter(vecs * edge_mask, i, dim=0, dim_size=s.size(0), reduce="sum")
            vec_cnt = scatter(edge_mask, i, dim=0, dim_size=s.size(0), reduce="sum").clamp(min=1.0)
            edge_vec_mean = vec_sum / vec_cnt
        else:
            edge_vec_mean = scatter(vecs, i, reduce="mean", dim=0, dim_size=s.size(0))
        edge_cross = torch.cross(vecs, edge_vec_mean[i], dim=-1)
        edge_vertical = torch.cross(edge_diff, edge_cross, dim=-1)
        edge_frame = torch.cat(
            (edge_diff.unsqueeze(-1), edge_cross.unsqueeze(-1), edge_vertical.unsqueeze(-1)), dim=-1
        )

        S_i_j = self.S_vector(
            s,
            edge_diff.unsqueeze(-1),
            edge_index,
            radial_hidden,
            getattr(self, "use_fused_ops", False),
            transport=transport,
        )

        if (
            getattr(self, "use_fused_ops", False)
            and _fused_ops is not None
            and _fused_ops.supports(S_i_j, edge_frame, *self.lin.parameters())
        ):
            # Fused Triton kernel: frame projection + square + 3->H/4->1 MLP
            # entirely in registers — eliminates the two [E,H,H/4] hidden
            # blocks (the model's largest allocation) and their autograd
            # copies. Math-identical to the reference block below.
            scalar3, scalar4 = _fused_ops.fused_scalarization_mlp(
                S_i_j,
                edge_frame,
                i,
                j,
                self.lin,
                self.hidden_channels,
                inference_only=(prefix != "train" and compute_forces),
            )
        else:
            # Scalarization via bmm: out[e,f,h] = sum_d edge_frame[e,d,f] * S[e,d,h].
            # Math-equivalent to the broadcast+sum form but never materializes the
            # [E,3,3,H] product tensor; the frame-axis-1 square is written without
            # in-place aliasing (cleaner for autograd).
            frame_t = edge_frame.transpose(1, 2)
            scalrization1 = torch.bmm(frame_t, S_i_j[i])
            sender = S_i_j[j]
            scalrization2 = torch.bmm(frame_t, sender if transport is None else transport(sender))
            s1_0, s1_1, s1_2 = scalrization1.unbind(dim=1)
            scalrization1 = torch.stack((s1_0, s1_1 * s1_1, s1_2), dim=1)
            s2_0, s2_1, s2_2 = scalrization2.unbind(dim=1)
            scalrization2 = torch.stack((s2_0, s2_1 * s2_1, s2_2), dim=1)

            scalar3 = (
                self.lin(torch.permute(scalrization1, (0, 2, 1)))
                + torch.permute(scalrization1, (0, 2, 1))[:, :, 0].unsqueeze(2)
            ).squeeze(-1) / math.sqrt(self.hidden_channels)
            scalar4 = (
                self.lin(torch.permute(scalrization2, (0, 2, 1)))
                + torch.permute(scalrization2, (0, 2, 1))[:, :, 0].unsqueeze(2)
            ).squeeze(-1) / math.sqrt(self.hidden_channels)

        edge_weight = torch.cat((scalar3, scalar4), dim=-1) * rbounds.unsqueeze(-1)
        edge_weight = torch.cat((edge_weight, radial_hidden, radial_emb), dim=-1)

        # Quantum state kept as a (q_real, q_imag) pair of real tensors —
        # math-equivalent to the original complex representation, avoids
        # complex GEMMs on a real-valued s (whose imaginary part is zero).
        quantum = torch.matmul(z_emb, self.kernel1)
        q_real, q_imag = torch.split(quantum, self.chi1, dim=-1)

        rope: Optional[Tensor] = None
        msg_weight: Optional[Tensor] = edge_mask
        if smooth_cutoff:
            msg_weight = rbounds.unsqueeze(-1)
        for id, (message_layer, fte) in enumerate(zip(self.message_layers, self.FTEs)):
            rope, ds, dvec = message_layer(
                s,
                vec,
                edge_index,
                radial_emb,
                edge_weight,
                edge_diff,
                rope,
                msg_weight,
                inference_only=(prefix != "train" and (compute_forces or not torch.is_grad_enabled())),
                transport=transport,
            )

            s = s + ds
            vec = vec + dvec

            # new_q[b,k] = sum_{i,l} K[i,k,l] * s[b,i] * q[b,l] with
            # K = kernels_real[id] + i*kernels_imag[id]: contract s first
            # (two real GEMMs), then a batched mat-vec in real/imag parts.
            Mr = torch.matmul(s, self.kernels_real[id].reshape(self.hidden_channels, -1)).view(
                -1, self.chi1, self.chi1
            )
            Mi = torch.matmul(s, self.kernels_imag[id].reshape(self.hidden_channels, -1)).view(
                -1, self.chi1, self.chi1
            )
            nr = torch.bmm(Mr, q_real.unsqueeze(-1)) - torch.bmm(Mi, q_imag.unsqueeze(-1))
            ni = torch.bmm(Mr, q_imag.unsqueeze(-1)) + torch.bmm(Mi, q_real.unsqueeze(-1))
            nr = nr.squeeze(-1)
            ni = ni.squeeze(-1)
            square = nr * nr + ni * ni
            qnorm = torch.sqrt(smooth_floor(square, self.eps**2, torch, cinf) if width else square)
            q_real = nr / (self.eps + qnorm)
            q_imag = ni / (self.eps + qnorm)

            ds, dvec = fte(s, vec)
            s = s + ds
            vec = vec + dvec

        s = (
            self.last_layer(s)
            + self.last_layer_quantum(torch.cat([q_real, q_imag], dim=-1)) / self.chi1
        )

        if s.dim() == 2:
            s = self.a[z].unsqueeze(1) * s + self.b[z].unsqueeze(1)
        elif s.dim() == 1:
            s = (self.a[z] * s + self.b[z]).unsqueeze(1)
        else:
            raise ValueError(f"Unexpected shape of s: {s.shape}")

        atom_energy = s.squeeze(-1) if s.dim() == 2 and s.size(-1) == 1 else s
        if has_moments(self):
            atom_energy = atom_energy + torch_moment(self, vecs, dist, i, z.numel(), edge_mask)
        if getattr(self, "apply_zbl", False):
            repulsion = pair_energy(self, dist, z[i], z[j])
            if edge_mask is not None:
                repulsion = repulsion * edge_mask.squeeze(-1)
            atom_energy = atom_energy + 0.5 * scatter(repulsion, i, dim=0, dim_size=z.numel())
        # dim_size from natoms metadata (== max(batch)+1) avoids the implicit
        # index.max() GPU->CPU sync so the step stays CUDA-graph capturable.
        total_energy = scatter(
            atom_energy, batch, dim=0, dim_size=int(data.natoms.numel()), reduce=self.readout
        ).squeeze()

        if self.use_sigmoid:
            if return_atom_energy:
                raise ValueError("Per-atom energy is not defined when sigmoid readout is enabled")
            total_energy = torch.sigmoid((total_energy - 0.5) * 5)

        if compute_stress:
            if data.displacement is not None:
                stress, forces = self.cal_stress_and_force(
                    total_energy, pos, data.displacement, data.cell, prefix
                )
                stress = stress.view(-1, 3)
                if not compute_forces:
                    forces = None
            else:
                stress = None
                forces = None
            if return_atom_energy:
                return total_energy, forces, stress, atom_energy
            return total_energy, forces, stress
        elif compute_forces:
            forces = self.cal_forces(total_energy, pos, prefix)
            if return_atom_energy:
                return total_energy, forces, None, atom_energy
            return total_energy, forces, None

        if return_atom_energy:
            return total_energy, None, None, atom_energy
        return total_energy, None, None

    def cal_forces(self, energy, positions, prefix: str = "infer"):
        graph = prefix == "train"
        grad_outputs = torch.jit.annotate(List[Optional[torch.Tensor]], [torch.ones_like(energy)])
        forces = torch.autograd.grad(
            outputs=[energy],
            inputs=[positions],
            grad_outputs=grad_outputs,
            create_graph=graph,
            retain_graph=graph,
            allow_unused=True,
        )[0]
        assert forces is not None, "Gradient should not be None"
        return -forces

    def cal_stress_and_force(
        self,
        energy: Tensor,
        positions: Tensor,
        displacement: Optional[Tensor],
        cell: Tensor,
        prefix: str,
    ) -> Tuple[Tensor, Tensor]:
        if displacement is None:
            raise ValueError("displacement cannot be None for stress calculation")
        graph = prefix == "train"
        grad_outputs = torch.jit.annotate(List[Optional[torch.Tensor]], [torch.ones_like(energy)])
        output = torch.autograd.grad(
            [energy],
            [displacement, positions],
            grad_outputs=grad_outputs,
            create_graph=graph,
            retain_graph=graph,
            allow_unused=True,
        )
        virial = output[0] if output[0] is not None else torch.zeros_like(cell)
        assert virial is not None, "Virial tensor should not be None"
        volume = torch.abs(torch.linalg.det(cell))
        volume_expanded = volume.reshape(-1, 1, 1)
        stress = virial / volume_expanded
        force = output[1]

        assert force is not None, "Forces tensor should not be None"
        return stress, -force
