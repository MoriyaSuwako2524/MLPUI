"""Data-driven configuration and diabatic initialisation for transition models.

Used by the Trainer (``ModelBackend.initialize_from_data``) and the Web worker
(``ModelBackend.configure_from_data``) so that a new transition model can be
trained from a dataset alone, without a run script.
"""
import numpy as np


def _states(value):
    value = np.asarray(value)
    return 1 if value.ndim == 1 else int(value.shape[-1])


def dataset_summary(data):
    """Atom count, atom ordering and number of states of a transition dataset.

    Returns ``{"atoms", "z", "fixed_order", "states", "samples"}``; ``fixed_order``
    is True when every structure has the same atomic numbers in the same order.
    """
    if len(data) == 0:
        raise ValueError("Transition dataset is empty")
    first = data[0]
    z0 = np.asarray(first["z"])
    fixed = True
    for index in range(1, len(data)):
        z = np.asarray(data[index]["z"])
        if z.shape != z0.shape or not np.array_equal(z, z0):
            fixed = False
            break
    states = None
    if "transition_charges" in first or "excitation_energies" in first:
        states = _states(first.get("transition_charges", first.get("excitation_energies")))
    elif "transition_dipole" in first:
        dipole = np.asarray(first["transition_dipole"])
        states = 1 if dipole.ndim == 1 else int(dipole.shape[0])
    return {"atoms": int(len(z0)), "z": z0.astype(int).tolist(), "fixed_order": fixed,
            "states": states, "samples": len(data)}


def configure_from_data(config, summary):
    """Return (config, notes): adjust size fields that must follow the data."""
    config = dict(config)
    notes = []
    if summary["states"] is not None and config["num_states"] != summary["states"]:
        notes.append(f"num_states {config['num_states']} -> {summary['states']} (from labels)")
        config["num_states"] = summary["states"]
    needs_order = config["atom_index_embedding"] or config["diabatic_states"] or config["global_basis"]
    if needs_order:
        if not summary["fixed_order"]:
            raise ValueError("atom_index_embedding / diabatic_states require every structure to use the "
                             "same atoms in the same order (single-molecule dataset)")
        if config["atom_index_embedding"] != summary["atoms"]:
            notes.append(f"atom_index_embedding {config['atom_index_embedding']} -> {summary['atoms']} (atoms per structure)")
            config["atom_index_embedding"] = summary["atoms"]
    if config["diabatic_states"] and config["diabatic_states"] < config["num_states"]:
        value = config["num_states"] + 1
        notes.append(f"diabatic_states {config['diabatic_states']} -> {value} (must be >= num_states)")
        config["diabatic_states"] = value
    return config, notes


def diabatic_initialization(data, num_states, diabatic_states, *, iterations=20, spacing=0.25):
    """Templates + residual PCA basis [N, M] and diabatic energy offsets [M].

    * columns 0..S-1: per-state sign-aligned mean transition-charge template
      (iterated sign agreement with the current template);
    * columns S..M-1: leading principal directions of the label charges after
      projecting out the templates, scaled to the mean template norm;
    * offsets: mean label excitation energies, extra diabats spaced by ``spacing``
      above the highest state (zeros when no energy labels are present).
    """
    S, M = int(num_states), int(diabatic_states)
    charges, energies = [], []
    for index in range(len(data)):
        sample = data[index]
        q = np.asarray(sample["transition_charges"], dtype=np.float64)
        charges.append(q[:, None] if q.ndim == 1 else q)
        if "excitation_energies" in sample:
            energies.append(np.asarray(sample["excitation_energies"], dtype=np.float64).reshape(-1))
    Tr = np.stack(charges)                                                    # [F, N, S]
    if Tr.shape[2] != S:
        raise ValueError(f"transition_charges has {Tr.shape[2]} states, model expects {S}")
    N = Tr.shape[1]
    templates = []
    for k in range(S):
        X = Tr[:, :, k]
        t = X[np.argmax((X ** 2).sum(1))]
        for _ in range(iterations):
            s = np.sign(X @ t)
            s[s == 0] = 1
            t = (X * s[:, None]).mean(0)
        templates.append(t)
    templates = np.stack(templates, 1)                                        # [N, S]
    basis = np.zeros((N, M))
    basis[:, :S] = templates
    if M > S:
        Q, _ = np.linalg.qr(templates)
        A = Tr.transpose(0, 2, 1).reshape(-1, N)
        A = A - (A @ Q) @ Q.T
        _, V = np.linalg.eigh(A.T @ A)
        k = min(M - S, N)                       # tiny molecules: fewer atoms than extra diabats
        V = np.ascontiguousarray(V[:, ::-1][:, :k])
        basis[:, S:S + k] = V * np.sqrt((templates ** 2).sum(0).mean())
    if energies:
        mean = np.stack(energies).mean(0)
        e0 = np.concatenate([mean, mean[-1] + spacing * np.arange(1, M - S + 1)])
    else:
        e0 = None
    return basis, e0
