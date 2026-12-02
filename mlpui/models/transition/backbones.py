"""Alternative representation backbones for the transition-property heads.

Each adapter maps (z, pos, batch, count) -> invariant per-atom features [atoms, width]
that the transition heads (local / global basis / diabatic) consume unchanged.
TensorNet stays the default and keeps its own module path for checkpoint compatibility.
"""
import torch
from torch import nn

BACKBONES = ('tensornet', 'newtonnet', 'mace')
MACE_ELEMENTS = [1, 5, 6, 7, 8, 9, 15, 16, 17]


class NewtonNetBackbone(nn.Module):
    """NewtonNet message passing; returns the final invariant atom_node features."""

    def __init__(self, width, num_layers, cutoff, n_basis):
        super().__init__()
        from mlpui.models.newtonnet.models.newtonnet import NewtonNet
        self.net = NewtonNet(cutoff=float(cutoff), n_features=width, n_basis=n_basis,
                             n_interactions=num_layers, activation='swish', output_properties=[])

    def forward(self, z, pos, batch, count):
        cell = pos.new_zeros(count, 3, 3)                # all-zero cell = nonperiodic
        return self.net(z, pos, cell, batch).atom_node


class MACEBackbone(nn.Module):
    """MLPUI's pinned ScaleShiftMACE; returns the final-layer num_channels x 0e scalars."""

    def __init__(self, width, num_layers, cutoff, precision, *, max_ell, max_L, correlation,
                 avg_num_neighbors, elements):
        super().__init__()
        from mlpui.models.mace.mlpui_model import MACEModel
        elements = [int(e) for e in elements]
        self.width, self.r_max = width, float(cutoff)
        self.net = MACEModel(dict(
            source_version='0.3.16', precision=precision, atomic_numbers=elements,
            atomic_energies={str(e): 0.0 for e in elements}, r_max=float(cutoff), num_bessel=8,
            num_polynomial_cutoff=5, max_ell=max_ell, num_channels=width, max_L=max_L,
            num_interactions=num_layers, correlation=correlation, readout_channels=16,
            radial_MLP=[64, 64, 64], avg_num_neighbors=float(avg_num_neighbors),
            atomic_inter_scale=1.0, atomic_inter_shift=0.0, predict_charges=False,
            charge_hidden_channels=32, charge_constraint=False))
        self.register_buffer('elements', torch.tensor(elements, dtype=torch.long), persistent=False)

    def forward(self, z, pos, batch, count):
        attrs = z[:, None] == self.elements.to(z.device)[None, :]
        if not bool(attrs.any(1).all()):
            raise ValueError('MACE backbone: atomic number outside mace_atomic_numbers')
        with torch.no_grad():                            # graph topology only; no gradient needed
            d = torch.cdist(pos.detach(), pos.detach())
            mask = (batch[:, None] == batch[None, :]) & (d < self.r_max)
            mask.fill_diagonal_(False)
            i, j = mask.nonzero(as_tuple=True)
        counts = torch.bincount(batch, minlength=count)
        ptr = torch.cat([counts.new_zeros(1), torch.cumsum(counts, 0)])
        graph = dict(positions=pos, node_attrs=attrs.to(pos.dtype), batch=batch, ptr=ptr,
                     edge_index=torch.stack([i, j]), shifts=pos.new_zeros(len(i), 3),
                     unit_shifts=pos.new_zeros(len(i), 3), cell=pos.new_zeros(count, 3, 3),
                     head=torch.zeros(count, dtype=torch.long, device=pos.device))
        out = self.net(graph, compute_force=False)
        return out['node_feats'][:, -self.width:]
