"""TensorNet backend for excited-state transition charges / transition dipoles.

Dataset fields (NpyDataset):
  transition_charges  atomic layout with a trailing state axis: dense [S_frames, N, n_states]
                      or ragged [A, n_states]; [.., N] / [A] is accepted when n_states == 1
  transition_dipole   [S_frames, n_states, 3] (or [S_frames, 3] when n_states == 1), e*angstrom

``atom_index_embedding: N`` (N > 0) adds a learned embedding of each atom's index within
its structure (0..N-1). It breaks permutation invariance on purpose: an invariant per-atom
scalar head cannot represent transition charges that are antisymmetric under a molecular
symmetry operation (q_P(i) = -q_i), and is driven to q = 0. Only valid when every structure
uses the same atom ordering (single-molecule datasets).

Labels may carry an arbitrary sign per (frame, state). The Trainer calls
``align_targets`` per structure, which flips each state's label sign to the
exact minimiser of the weighted MSE (see mlpui.models.transition.phase), so
training loss and evaluation metrics are phase invariant.
"""
import copy
import math

import numpy as np
import torch

from .base import ModelBackend


class TransitionBackend(ModelBackend):
    name = 'tensornet_transition'
    aliases = ('transition',)
    label = 'Transition charges / dipoles (TensorNet)'
    web_supported = True
    supports_evaluation_artifacts = False
    supports_evaluation_plots = True
    training_targets = ('transition_charges', 'transition_dipole', 'excitation_energies', 'excitation_forces')
    supports_batching = True

    def metadata(self):
        return {**super().metadata(), 'architecture': 'tensornet_transition_v1', 'prediction': True,
                'default_loss_weights': self.default_loss_weights(),
                'units': {'transition_charges': 'e', 'transition_dipole': 'e*angstrom',
                          'excitation_energies': 'energy unit', 'excitation_forces': 'energy unit/angstrom'},
                'config_hint': 'Single-molecule datasets (fixed atom order). num_states and atom_index_embedding '
                               'are set from the training labels; the diabatic head is initialised from '
                               'sign-aligned label templates. Loss is per-state sign (phase) invariant.'}

    def default_loss_weights(self):
        return {'transition_charges': 1.0e4, 'transition_dipole': 400.0, 'excitation_energies': 1000.0}

    def web_config(self):
        """Recommended starting point for new Web jobs (diabatic head, M = S + 1).

        num_states / atom_index_embedding are placeholders that configure_from_data
        replaces with the values of the training set.
        """
        return {**self.default_config(), 'num_layers': 3, 'cutoff_upper': 8.0, 'max_num_neighbors': 128,
                'num_states': 5, 'atom_index_embedding': 1, 'diabatic_states': 6}

    def default_config(self):
        return dict(schema_version=1, architecture='tensornet_transition_v1', precision=32,
                    embedding_dimension=128, num_layers=2, num_rbf=32, max_num_neighbors=64,
                    cutoff_upper=5.0, num_states=1, atomic_dipoles=False, atom_index_embedding=0,
                    global_basis=0, diabatic_states=0, backbone='tensornet', newtonnet_n_basis=20,
                    mace_max_ell=3, mace_max_L=1, mace_correlation=3, mace_avg_num_neighbors=10.0,
                    mace_atomic_numbers=[1, 5, 6, 7, 8, 9, 15, 16, 17],
                    units={'length': 'angstrom', 'charge': 'e', 'dipole': 'e*angstrom'})

    def _config(self, supplied):
        if (supplied.get('schema_version', 1) != 1
                or supplied.get('architecture', 'tensornet_transition_v1') != 'tensornet_transition_v1'):
            raise ValueError('Incompatible transition-property architecture')
        config = self.default_config()
        if set(supplied) - set(config):
            raise ValueError(f'Unknown transition config fields: {set(supplied) - set(config)}')
        config.update(copy.deepcopy(supplied))
        if config['precision'] not in (32, 64):
            raise ValueError('precision must be 32 or 64')
        for key in ('embedding_dimension', 'num_layers', 'num_rbf', 'max_num_neighbors', 'num_states'):
            if type(config[key]) is not int or config[key] < 1:
                raise ValueError(f'{key} must be a positive integer')
        cutoff = config['cutoff_upper']
        if not isinstance(cutoff, (int, float)) or not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError('cutoff_upper must be finite and positive')
        if type(config['atomic_dipoles']) is not bool:
            raise ValueError('atomic_dipoles must be boolean')
        if config['backbone'] not in ('tensornet', 'newtonnet', 'mace'):
            raise ValueError('backbone must be one of tensornet, newtonnet, mace')
        if config['atomic_dipoles'] and config['backbone'] != 'tensornet':
            raise ValueError('atomic_dipoles is only implemented for the tensornet backbone')
        for key in ('newtonnet_n_basis', 'mace_max_ell', 'mace_max_L', 'mace_correlation'):
            if type(config[key]) is not int or config[key] < (0 if key == 'mace_max_L' else 1):
                raise ValueError(f'{key} must be a positive integer')
        if type(config['atom_index_embedding']) is not int or config['atom_index_embedding'] < 0:
            raise ValueError('atom_index_embedding must be a non-negative integer (0 disables it; '
                             'otherwise the maximum number of atoms per structure)')
        if type(config['global_basis']) is not int or config['global_basis'] < 0:
            raise ValueError('global_basis must be a non-negative integer (0 disables it)')
        if type(config['diabatic_states']) is not int or config['diabatic_states'] < 0:
            raise ValueError('diabatic_states must be a non-negative integer (0 disables it)')
        if config['diabatic_states']:
            if not config['atom_index_embedding']:
                raise ValueError('diabatic_states requires atom_index_embedding (fixed atom ordering)')
            if config['diabatic_states'] < config['num_states']:
                raise ValueError('diabatic_states must be >= num_states')
            if config['global_basis']:
                raise ValueError('diabatic_states and global_basis are mutually exclusive')
        if config['global_basis'] and not config['atom_index_embedding']:
            raise ValueError('global_basis requires atom_index_embedding (fixed atom ordering)')
        if config['units'] != {'length': 'angstrom', 'charge': 'e', 'dipole': 'e*angstrom'}:
            raise ValueError('Transition model requires angstrom / e / e*angstrom after dataset conversion')
        return config

    # ---- data-driven setup ------------------------------------------------------
    def configure_from_data(self, config, data):
        from mlpui.models.transition.init import dataset_summary, configure_from_data
        return configure_from_data(self._config(config), dataset_summary(data))

    def initialize_from_data(self, model, data):
        """Template + residual-PCA diabatic basis and mean-energy offsets (diabatic head only)."""
        if not getattr(model, 'diabatic', 0) or getattr(model, '_diabatic_initialized', False):
            return None
        if len(data) == 0 or 'transition_charges' not in data[0]:
            return None
        from mlpui.models.transition.init import diabatic_initialization
        basis, e0 = diabatic_initialization(data, model.num_states, model.diabatic)
        if e0 is None:
            e0 = model.dia_energy0.detach().cpu().double().numpy()
        model.init_diabatic(basis, e0)
        return {'diabatic_init': 'templates+residual_pca', 'energy_offsets': [float(v) for v in e0]}

    def configure_targets(self, config, targets):
        if set(targets) - set(self.training_targets):
            raise ValueError(f'Unsupported transition target: {set(targets) - set(self.training_targets)}')
        config = self._config(config)
        if 'excitation_energies' in targets and not config['diabatic_states']:
            raise ValueError('excitation_energies is predicted only by the diabatic head (diabatic_states > 0)')
        return config

    def training_config(self, config, targets, dtype):
        config = self.configure_targets(config, targets)
        config['precision'] = 64 if dtype == torch.float64 else 32
        return config

    def add_charge_head(self, config):
        raise ValueError('Transition charges are the native output; use transition_charges, not charges')

    def matches(self, state):
        if isinstance(state, torch.nn.Module):
            return type(state).__module__ == 'mlpui.models.transition.model'
        return 'transition_schema' in state

    def build_model(self, config):
        from mlpui.models.transition.model import TransitionTensorNet
        return TransitionTensorNet(self._config(config))

    def load_model(self, state, config):
        if not config:
            raise ValueError('Transition model loading requires model_config')
        if 'transition_schema' not in state:
            raise ValueError('Not a transition-property checkpoint')
        model = self.build_model(config)
        model.load_state_dict(state, strict=True)
        return model

    def validate_training(self, model, config, targets):
        self.configure_targets(config, targets)

    def validate_checkpoint_config(self, saved_config, requested_config):
        if saved_config:
            saved, requested = self._config(saved_config), self._config(requested_config)
            saved.pop('precision')
            requested.pop('precision')
            if saved != requested:
                raise ValueError('Transition checkpoint config cannot be overridden')

    def available_properties(self, model):
        return set(self.training_targets)

    def validate_constraint(self, model):
        raise ValueError('Total-charge constraint does not apply: transition charges always sum to zero')

    # ---- inputs -------------------------------------------------------------
    def prepare_inputs(self, atoms, device, dtype, *, length_to_angstrom=1.,
                       charge=None, spin=0, require_charge=False, model=None):
        data, _, periodic = self.geometry(atoms, device, dtype, length_to_angstrom, charge, False)
        if periodic:
            raise ValueError('Transition model is nonperiodic')
        data.pop('batch')
        data['charge'] = torch.tensor([0. if charge is None else float(charge)], device=device, dtype=dtype)
        return data

    def prepare_sample(self, sample, device, dtype, *, model=None):
        if any(k in sample for k in ('mm_pos', 'mm_charges')):
            raise ValueError('Transition model v1 is gas phase; MM environment fields are not supported')
        if np.any(sample.get('pbc', False)):
            raise ValueError('Transition model is nonperiodic')
        z = np.asarray(sample['z'])
        pos = np.asarray(sample['pos'], dtype=np.float64)
        if z.ndim != 1 or len(z) == 0 or z.dtype.kind not in 'iu' or pos.shape != (len(z), 3):
            raise ValueError('Invalid transition sample shapes')
        inputs = {'z': torch.as_tensor(z, dtype=torch.long, device=device),
                  'pos': torch.tensor(pos, dtype=dtype, device=device)}
        batch = sample.get('batch')
        if batch is not None:
            inputs['batch'] = torch.as_tensor(np.asarray(batch), dtype=torch.long, device=device)
            count = int(inputs['batch'].max()) + 1
        else:
            count = 1
        charge = np.asarray(sample.get('charge', np.zeros(count)), dtype=np.float64).reshape(-1)
        if charge.shape != (count,) or not np.isfinite(charge).all():
            raise ValueError('Supply one finite total charge per structure')
        inputs['charge'] = torch.tensor(charge, dtype=dtype, device=device)
        return inputs

    def prepare_batch(self, samples, device, dtype, *, model=None):
        if any('batch' in s for s in samples):
            return None
        atoms = [len(np.asarray(s['z'])) for s in samples]
        merged = {'z': np.concatenate([np.asarray(s['z']) for s in samples]),
                  'pos': np.concatenate([np.asarray(s['pos']).reshape(-1, 3) for s in samples]),
                  'batch': np.repeat(np.arange(len(samples)), atoms),
                  'charge': np.array([float(np.asarray(s.get('charge', 0)).reshape(-1)[0]) for s in samples])}
        if any(np.any(s.get('pbc', False)) for s in samples):
            merged['pbc'] = True
        if any(k in s for s in samples for k in ('mm_pos', 'mm_charges')):
            merged['mm_pos'] = True   # rejected by prepare_sample with the gas-phase message
        return self.prepare_sample(merged, device, dtype, model=model), {'atoms': atoms}

    def forward(self, model, inputs, properties):
        if set(properties) - set(self.training_targets):
            raise ValueError('Unsupported transition property')
        if 'excitation_forces' not in set(properties):
            return model(**inputs, properties=properties)
        # -d(E_1 - E_0)/dR of the lowest adiabatic excited state (diabatic eigenvalue 0).
        if not getattr(model, 'diabatic', 0):
            raise ValueError('excitation_forces requires diabatic_states > 0')
        inputs = dict(inputs)
        pos = inputs['pos']
        if not pos.requires_grad:
            pos = pos.detach().requires_grad_(True)
            inputs['pos'] = pos
        rest = tuple(p for p in properties if p != 'excitation_forces')
        with torch.enable_grad():
            out = model(**inputs, properties=rest)
            e1 = out['excitation_energies'][..., 0].sum()
            grad, = torch.autograd.grad(e1, pos, create_graph=model.training)
        out['excitation_forces'] = -grad
        return out

    # ---- phase --------------------------------------------------------------
    def align_targets(self, model, predictions, targets, weights):
        """Per-structure, per-state label sign that minimises the weighted MSE."""
        from mlpui.models.transition.phase import align_transition_targets
        return align_transition_targets(model.num_states, predictions, targets, weights)
