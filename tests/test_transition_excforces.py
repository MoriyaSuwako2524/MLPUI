import numpy as np, pytest, torch
from mlpui.backends import get_backend
from mlpui.training import Trainer, TrainingConfig


def _cfg(M=4, S=3, N=5):
    return dict(schema_version=1, architecture="tensornet_transition_v1", precision=64, embedding_dimension=16,
                num_layers=1, num_rbf=8, max_num_neighbors=16, cutoff_upper=5.0, num_states=S, atomic_dipoles=False,
                atom_index_embedding=N, global_basis=0, diabatic_states=M,
                units={"length": "angstrom", "charge": "e", "dipole": "e*angstrom"})


def _randomize(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if not p.abs().sum():          # zero-initialized heads -> make energies geometry dependent
                p.copy_(0.1 * torch.randn(p.shape, generator=g, dtype=p.dtype))
    return model


def _sample(rng, N=5, S=3):
    return dict(z=np.array([6, 6, 7, 8, 1]), pos=rng.normal(size=(N, 3)) * 1.2, charge=np.array([0.0]),
                transition_charges=rng.normal(size=(N, S)) * 0.05, transition_dipole=rng.normal(size=(S, 3)),
                excitation_energies=np.sort(rng.uniform(2, 4, S)), excitation_forces=rng.normal(size=(N, 3)) * 0.1)


def test_excitation_forces_match_finite_difference():
    torch.manual_seed(0)
    be = get_backend("tensornet_transition")
    m = _randomize(be.build_model(_cfg()).double()).eval()
    s = _sample(np.random.default_rng(1))
    F = be.forward(m, be.prepare_sample(s, "cpu", torch.float64, model=m),
                   ("excitation_energies", "excitation_forces"))["excitation_forces"].detach().numpy()
    h, fd = 1e-5, np.zeros_like(F)
    for a in range(5):
        for k in range(3):
            e = []
            for d in (h, -h):
                p = s["pos"].copy(); p[a, k] += d
                with torch.no_grad():
                    o = be.forward(m, be.prepare_sample(dict(s, pos=p), "cpu", torch.float64, model=m), ("excitation_energies",))
                e.append(float(o["excitation_energies"][0]))
            fd[a, k] = -(e[0] - e[1]) / (2 * h)
    assert np.abs(F).max() > 0
    assert np.allclose(F, fd, atol=1e-6)


def test_excitation_forces_requires_diabatic():
    be = get_backend("tensornet_transition")
    m = be.build_model(dict(_cfg(), diabatic_states=0)).double()
    inp = be.prepare_sample(_sample(np.random.default_rng(0)), "cpu", torch.float64, model=m)
    with pytest.raises(ValueError):
        be.forward(m, inp, ("transition_charges", "excitation_forces"))


@pytest.mark.parametrize("batched", [False, True])
def test_excitation_forces_training(batched, tmp_path):
    from mlpui.data import NpyDataset
    rng = np.random.default_rng(2)
    data = [_sample(rng) for _ in range(4)]
    cfg = TrainingConfig(epochs=2, batch_size=2, learning_rate=1e-3, dtype=torch.float64, device="cpu", batched=batched,
                         loss_weights={"transition_charges": 1.0, "excitation_energies": 1.0, "excitation_forces": 1.0})
    tr = Trainer("tensornet_transition", _cfg(), cfg)
    _randomize(tr.model)
    # the force term alone back-propagates into the representation (second-order autograd)
    err = tr._errors(data[0])["excitation_forces"]
    tr._losses({"excitation_forces": err})[0].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for n, p in tr.model.named_parameters() if n.startswith("representation"))
    tr.optimizer.zero_grad(set_to_none=True)
    for name, rows in (("train", data), ("val", data[:2])):
        d = tmp_path / name; d.mkdir()
        for key in ("z", "pos", "transition_charges", "transition_dipole", "excitation_energies", "excitation_forces"):
            np.save(d / f"{key}.npy", np.stack([r[key] for r in rows]))
    ds = NpyDataset(tmp_path / "train")
    assert ds[0]["excitation_forces"].shape == (5, 3)
    hist = tr.fit(ds, NpyDataset(tmp_path / "val"))
    v = hist[-1]["validation"]["excitation_forces"]
    assert np.isfinite(v["rmse"] if isinstance(v, dict) else v)
