"""
Parameter-matched model suite for 3D physical equilibrium reasoning:
  1. FeedforwardTransformer: 6-layer non-recurrent Transformer baseline.
  2. LoopedTransformer: Weight-tied recurrent Transformer (iterated L=1..24 steps).
  3. EnergyBasedReasoner (EBR): Learned scalar energy E_theta(x, y) with Continuous
     Modern Hopfield associative term, minimized via damped gradient descent.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class SmoothMultiheadSelfAttention(nn.Module):
    """Explicit QKV multi-head self-attention supporting exact second-order autograd (create_graph=True)."""

    def __init__(self, d_model: int, nhead: int):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D)
        return self.out_proj(out)


class SmoothTransformerLayer(nn.Module):
    """Pre-norm Transformer encoder layer using smooth GELU activations (C^inf for EBR gradients)."""

    def __init__(self, d_model: int, nhead: int, d_ff: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = SmoothMultiheadSelfAttention(d_model, nhead)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h)
        h2 = self.norm2(x)
        x = x + self.fc2(F.gelu(self.fc1(h2)))
        return x


class FeedforwardTransformer(nn.Module):
    """Standard non-recurrent 6-layer Transformer baseline (~1.0M params)."""

    def __init__(
        self,
        in_dim: int = 9,
        d_model: int = 128,
        nhead: int = 4,
        d_ff: int = 384,
        num_layers: int = 6,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.layers = nn.ModuleList(
            [SmoothTransformerLayer(d_model, nhead, d_ff) for _ in range(num_layers)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2),
        )

    def forward(
        self,
        features: torch.Tensor,
        init_xy: torch.Tensor,
        num_steps: int = 6,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        h = self.in_proj(features)
        for layer in self.layers:
            h = layer(h)
        delta = self.head(h)
        pred = init_xy + delta
        pred = pred.clone()
        pred[:, 0, :] = 0.0
        # Flat trajectory across num_steps for uniform evaluation API
        traj = pred.unsqueeze(1).expand(-1, num_steps + 1, -1, -1).clone()
        traj[:, 0, :, :] = init_xy
        return {"pred": pred, "trajectory": traj}

    def estimate_step_flops(self, n_blocks: int) -> tuple[float, float]:
        """Returns (one_time_flops, per_step_flops) for a single sample."""
        d = self.d_model
        d_ff = self.layers[0].fc1.out_features
        # Per transformer layer: 4*N*d^2 (QKV+O) + 2*N^2*d (attn) + 2*N*d*d_ff (FFN), x2 for MACs->FLOPs
        layer_flops = 2.0 * (4 * n_blocks * d * d + 2 * n_blocks * n_blocks * d + 2 * n_blocks * d * d_ff)
        return float(self.num_layers * layer_flops), 0.0


class LoopedTransformer(nn.Module):
    """
    Weight-tied recurrent Looped Transformer (~1.0M params).

    Maintains recurrent latent state h_t and coordinate estimate y_t.
    At each loop t = 0..L-1:
      h_in = h_t + c_x + y_proj(y_t, y_t - y_init)
      h_{t+1} = Core(h_in)
      y_{t+1} = y_t + Readout(h_{t+1})  (with block 0 anchored at (0,0))
    """

    def __init__(
        self,
        in_dim: int = 9,
        d_model: int = 208,
        nhead: int = 4,
        d_ff: int = 640,
        core_layers: int = 2,
    ):
        super().__init__()
        self.d_model = d_model
        self.core_layers = core_layers
        self.x_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.y_proj = nn.Sequential(
            nn.Linear(4, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.core = nn.ModuleList(
            [SmoothTransformerLayer(d_model, nhead, d_ff) for _ in range(core_layers)]
        )
        self.state_norm = nn.LayerNorm(d_model)
        self.readout = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),
        )

    def forward(
        self,
        features: torch.Tensor,
        init_xy: torch.Tensor,
        num_steps: int = 6,
        inject_noise_std: float = 0.0,
        kick_step: int | None = None,
        kick_delta: torch.Tensor | None = None,
        latent_kick_std: float = 0.0,
        kick_generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        B, N, _ = features.shape
        c_x = self.x_proj(features)
        h = torch.zeros_like(c_x)
        y = init_xy.clone()
        y[:, 0, :] = 0.0

        traj = [y.clone()]
        for t in range(num_steps):
            if kick_step is not None and t == kick_step:
                if kick_delta is not None:
                    y = y + kick_delta
                    y[:, 0, :] = 0.0
                if latent_kick_std > 0.0:
                    h_rms = h.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp(min=1e-4)
                    noise = torch.randn(h.shape, device=h.device, dtype=h.dtype, generator=kick_generator)
                    h = h + noise * (latent_kick_std * h_rms)

            if self.training and inject_noise_std > 0.0 and t > 0:
                y_in = y + torch.randn_like(y) * inject_noise_std
                y_in[:, 0, :] = 0.0
            else:
                y_in = y

            y_feat = torch.cat([y_in, y_in - init_xy], dim=-1)
            h_in = self.state_norm(h + c_x + self.y_proj(y_feat))
            h_next = h_in
            for layer in self.core:
                h_next = layer(h_next)
            h = h_next
            delta = self.readout(h)
            y = y + delta
            y = y.clone()
            y[:, 0, :] = 0.0
            traj.append(y.clone())

        traj_t = torch.stack(traj, dim=1)  # (B, L+1, N, 2)
        return {"pred": y, "trajectory": traj_t}

    def estimate_step_flops(self, n_blocks: int) -> tuple[float, float]:
        d = self.d_model
        d_ff = self.core[0].fc1.out_features
        one_time = 2.0 * (n_blocks * 9 * d + n_blocks * d * d)
        layer_flops = 2.0 * (4 * n_blocks * d * d + 2 * n_blocks * n_blocks * d + 2 * n_blocks * d * d_ff)
        per_step = self.core_layers * layer_flops + 2.0 * (n_blocks * 4 * d + n_blocks * d * d + n_blocks * d * (d // 2))
        return float(one_time), float(per_step)


class EnergyBasedReasoner(nn.Module):
    """
    Energy-Based Reasoner (EBR) with Continuous Modern Hopfield associative energy
    and damped gradient-descent inference (~1.0M params).

    Architecture:
      1. Context Encoder Enc(x): 2-layer Transformer run ONCE per problem.
      2. Scalar Energy Network E_theta(c, y):
           E_int(z): smooth pairwise Transformer interaction potential
         + E_hopfield(q): Continuous Modern Hopfield log-sum-exp energy over M prototypes
         + E_anchor(y): small coercive quadratic confinement
      3. Reasoning: y^{(t+1)} = y^{(t)} - eta_t * grad_y E_theta(c, y^{(t)})
         with optional monotone Armijo-style energy damping at inference time.
    """

    def __init__(
        self,
        in_dim: int = 9,
        d_model: int = 144,
        nhead: int = 4,
        d_ff: int = 384,
        enc_layers: int = 2,
        energy_layers: int = 2,
        num_hopfield_patterns: int = 64,
        use_hopfield: bool = True,
        init_step_size: float = 0.35,
    ):
        super().__init__()
        self.d_model = d_model
        self.enc_layers = enc_layers
        self.energy_layers = energy_layers
        self.use_hopfield = use_hopfield
        self.num_hopfield_patterns = num_hopfield_patterns

        # 1. One-time static context encoder
        self.ctx_in = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.ctx_encoder = nn.ModuleList(
            [SmoothTransformerLayer(d_model, nhead, d_ff) for _ in range(enc_layers)]
        )

        # 2. Candidate state y -> energy token representation
        # Features per block: [y_x, y_z, y_x - init_x, y_z - init_z, y_x - y_{below,x}, y_z - y_{below,z}]
        self.y_embed = nn.Sequential(
            nn.Linear(6, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.fuse_norm = nn.LayerNorm(d_model)
        self.energy_blocks = nn.ModuleList(
            [SmoothTransformerLayer(d_model, nhead, d_ff) for _ in range(energy_layers)]
        )
        self.energy_norm = nn.LayerNorm(d_model)

        # Smooth scalar interaction energy head
        self.int_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.quad_head = nn.Linear(d_model, 16)

        # Continuous Modern Hopfield associative energy layer
        if use_hopfield:
            self.hopfield_q = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
            )
            self.hopfield_patterns = nn.Parameter(
                torch.randn(num_hopfield_patterns, d_model) * (1.0 / math.sqrt(d_model))
            )
            self.log_beta = nn.Parameter(torch.tensor(0.5))
            self.hopfield_weight = nn.Parameter(torch.tensor(0.35))

        # Small learnable coercive anchor weight & step size
        self.raw_anchor = nn.Parameter(torch.tensor(-2.0))
        self.raw_step = nn.Parameter(torch.tensor(math.log(math.exp(init_step_size) - 1.0)))

    @property
    def step_size(self) -> torch.Tensor:
        return F.softplus(self.raw_step).clamp(min=0.02, max=1.5)

    def encode_context(self, features: torch.Tensor) -> torch.Tensor:
        c = self.ctx_in(features)
        for layer in self.ctx_encoder:
            c = layer(c)
        return c

    def compute_energy(
        self,
        ctx: torch.Tensor,
        init_xy: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute scalar energy E_theta(x, y) of shape (B,).
        Smooth (C^inf) in y for clean first- and second-order autograd.
        """
        B, N, _ = y.shape
        # Neighbor relative displacement (block i minus block i-1)
        y_below = torch.cat([torch.zeros(B, 1, 2, device=y.device, dtype=y.dtype), y[:, :-1, :]], dim=1)
        y_rel = y - y_below
        y_feat = torch.cat([y, y - init_xy, y_rel], dim=-1)  # (B, N, 6)

        z = self.fuse_norm(ctx + self.y_embed(y_feat))
        for layer in self.energy_blocks:
            z = layer(z)
        z = self.energy_norm(z)

        # Interaction energy: smooth softplus + quadratic residual norm
        e_int = F.softplus(self.int_head(z)).mean(dim=(1, 2)) + 0.25 * self.quad_head(z).pow(2).mean(dim=(1, 2))

        # Continuous Modern Hopfield energy (Ramsauer et al., 2021)
        if self.use_hopfield:
            q = self.hopfield_q(z.mean(dim=1))  # (B, d_model)
            beta = F.softplus(self.log_beta) + 0.5
            # E_hopfield = -(1/beta) * logsumexp(beta * q @ Xi^T) + 0.5 * ||q||^2 / d_model
            logits = beta * (q @ self.hopfield_patterns.t()) / math.sqrt(self.d_model)
            e_hop = -(1.0 / beta) * torch.logsumexp(logits, dim=-1) + 0.5 * q.pow(2).mean(dim=-1)
            e_hop = F.softplus(self.hopfield_weight) * e_hop
        else:
            e_hop = 0.0

        # Coercive confinement anchor
        anchor_w = 0.05 * F.softplus(self.raw_anchor)
        e_anchor = 0.5 * anchor_w * (y - init_xy).pow(2).mean(dim=(1, 2))

        return e_int + e_hop + e_anchor

    def energy_and_grad(
        self,
        ctx: torch.Tensor,
        init_xy: torch.Tensor,
        y: torch.Tensor,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            y_req = y if y.requires_grad else y.detach().requires_grad_(True)
            energy = self.compute_energy(ctx, init_xy, y_req)
            grad = torch.autograd.grad(
                energy.sum(),
                y_req,
                create_graph=create_graph,
                retain_graph=create_graph,
            )[0]
        # Block 0 is anchored on ground at (0, 0)
        mask = torch.ones_like(grad)
        mask[:, 0, :] = 0.0
        grad = grad * mask
        return energy, grad

    def forward(
        self,
        features: torch.Tensor,
        init_xy: torch.Tensor,
        num_steps: int = 6,
        damped: bool = True,
        kick_step: int | None = None,
        kick_delta: torch.Tensor | None = None,
        step_size_override: float | None = None,
    ) -> dict[str, torch.Tensor]:
        ctx = self.encode_context(features)
        y = init_xy.clone()
        y[:, 0, :] = 0.0

        eta = self.step_size if step_size_override is None else torch.tensor(step_size_override, device=y.device)
        create_graph = self.training

        traj = [y.clone()]
        energies = []
        grad_norms = []

        for t in range(num_steps):
            if kick_step is not None and t == kick_step and kick_delta is not None:
                y = (y + kick_delta).detach()
                y[:, 0, :] = 0.0

            e_curr, g = self.energy_and_grad(ctx, init_xy, y, create_graph=create_graph)
            if t == 0:
                energies.append(e_curr.detach())
            g_norm = g.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1)
            grad_norms.append(g_norm.squeeze(-1).squeeze(-1).detach())

            # Smooth direction-preserving norm scaling (preserves exact descent direction -g)
            g_eff = g / (1.0 + g_norm / 2.5)

            if damped and not self.training:
                # Per-sample monotone energy backtracking (guarantees E(y_{t+1}) <= E(y_t))
                B = y.shape[0]
                step_scale = torch.full((B, 1, 1), float(eta.item()), device=y.device, dtype=y.dtype)
                best_y = y.clone()
                best_e = e_curr.detach().clone()
                active = torch.ones(B, device=y.device, dtype=torch.bool)
                for _ in range(4):
                    y_cand = y - step_scale * g_eff
                    y_cand[:, 0, :] = 0.0
                    with torch.no_grad():
                        e_cand = self.compute_energy(ctx, init_xy, y_cand)
                    improved = (e_cand <= best_e) & active
                    best_y = torch.where(improved.view(B, 1, 1), y_cand, best_y)
                    best_e = torch.where(improved, e_cand, best_e)
                    active = active & (~improved)
                    if not active.any():
                        break
                    step_scale = torch.where(active.view(B, 1, 1), step_scale * 0.5, step_scale)
                y = best_y.detach()
                energies.append(best_e.detach())
            else:
                y = y - eta * g_eff
                y_mask = torch.ones_like(y)
                y_mask[:, 0, :] = 0.0
                y = y * y_mask
                if not self.training:
                    with torch.no_grad():
                        e_next = self.compute_energy(ctx, init_xy, y)
                    energies.append(e_next.detach())
                else:
                    energies.append(e_curr.detach())

            traj.append(y.clone())

        traj_t = torch.stack(traj, dim=1)  # (B, L+1, N, 2)
        energies_t = torch.stack(energies, dim=1)  # (B, L+1)
        grad_norms_t = torch.stack(grad_norms, dim=1)  # (B, L)
        return {
            "pred": y,
            "trajectory": traj_t,
            "energies": energies_t,
            "grad_norms": grad_norms_t,
            "ctx": ctx,
        }

    def estimate_step_flops(self, n_blocks: int) -> tuple[float, float]:
        """
        Exact FLOPs estimate:
          - Context encoder runs ONCE (one_time).
          - Each EBR step runs energy_blocks forward (1x) + backward grad_y (2x) = 3x forward!
        """
        d = self.d_model
        d_ff = self.energy_blocks[0].fc1.out_features
        layer_flops = 2.0 * (4 * n_blocks * d * d + 2 * n_blocks * n_blocks * d + 2 * n_blocks * d * d_ff)
        one_time = self.enc_layers * layer_flops + 2.0 * (n_blocks * 9 * d + n_blocks * d * d)
        fwd_energy = self.energy_layers * layer_flops + 2.0 * (n_blocks * 6 * d + n_blocks * d * d)
        if self.use_hopfield:
            fwd_energy += 2.0 * (d * d + self.num_hopfield_patterns * d)
        # Forward + backward pass for grad_y E(x, y) is 3x forward pass
        per_step = 3.0 * fwd_energy
        return float(one_time), float(per_step)
