import numpy as np, pytest, torch
from mlpui.backends import get_backend
from mlpui.training import Trainer, TrainingConfig

S, M, N = 3, 4, 6
Z = np.array([6, 6, 7, 8, 1, 1])


def _cfg(backbone, **kw):
    c = dict(schema_version=1, architecture="tensornet_transition_v1", precision=64, embedding_dimension=16,
             num_layers=2, num_rbf=8, max_num_neighbors=16, cutoff_upper=4.0, num_states=S, atomic_dipoles=False,
             atom_index_embedding=N, global_basis=0, diabatic_states=M, backbone=backbone,
             units={"length": "angstrom", "charge": "e", "dipole": "e*angstrom"})
    if backbone == "mace":
        c.update(mace_max_ell=2, mace_correlation=2)
    c.update(kw)
    return c


def _randomize(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if p.is_floating_point() and not p.abs().sum():
                p.copy_(0.1 * torch.randn(p.shape, generator=g, dtype=p.dtype))
    return model


def _model(backbone):
    be = get_backend("tensornet_transition")
    torch.manual_seed(0)
    return be, _randomize(be.build_model(be._config(_cfg(backbone))).double()).eval()


def _sample(rng):
    return dict(z=Z, pos=rng.normal(size=(N, 3)) * 1.1, charge=np.array([0.0]),
                transition_charges=rng.normal(size=(N, S)) * 0.05, transition_dipole=rng.normal(size=(S, 3)),
                excitation_energies=np.sort(rng.uniform(2, 4, S)), excitation_forces=rng.normal(size=(N, 3)) * 0.1)


PROPS = ("transition_charges", "transition_dipole", "excitation_energies")


@pytest.mark.parametrize("backbone", ["newtonnet", "mace"])
def test_shapes_neutral_and_equivariance(backbone):
    be, m = _model(backbone)
    s = _sample(np.random.default_rng(1))
    o = be.forward(m, be.prepare_sample(s, "cpu", torch.float64, model=m), PROPS)
    q, mu, E = (o[k].detach().numpy() for k in PROPS)
    assert q.shape == (N, S) and mu.shape == (S, 3) and E.shape == (S,)
    assert np.allclose(q.sum(0), 0, atol=1e-10)
    assert np.allclose(mu, (q[:, :, None] * s["pos"][:, None, :]).sum(0))
    R = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))[0]
    o2 = be.forward(m, be.prepare_sample(dict(s, pos=s["pos"] @ R.T + 0.7), "cpu", torch.float64, model=m), PROPS)
    assert np.allclose(o2["excitation_energies"].detach().numpy(), E, atol=1e-8)
    assert np.allclose(o2["transition_charges"].detach().numpy(), q, atol=1e-8)
    assert np.allclose(o2["transition_dipole"].detach().numpy(), mu @ R.T, atol=1e-7)


@pytest.mark.parametrize("backbone", ["newtonnet", "mace"])
def test_batched_matches_single(backbone):
    be, m = _model(backbone)
    rng = np.random.default_rng(3); samples = [_sample(rng) for _ in range(3)]
    inp, lay = be.prepare_batch(samples, "cpu", torch.float64, model=m)
    ob = be.forward(m, inp, PROPS)
    for k, s in enumerate(samples):
        o = be.forward(m, be.prepare_sample(s, "cpu", torch.float64, model=m), PROPS)
        assert np.allclose(ob["excitation_energies"][k].detach().numpy(), o["excitation_energies"].detach().numpy(), atol=1e-8)
        assert np.allclose(ob["transition_charges"][k * N:(k + 1) * N].detach().numpy(), o["transition_charges"].detach().numpy(), atol=1e-8)


@pytest.mark.parametrize("backbone", ["newtonnet", "mace"])
def test_excitation_forces_finite_difference(backbone):
    be, m = _model(backbone)
    s = _sample(np.random.default_rng(4))
    F = be.forward(m, be.prepare_sample(s, "cpu", torch.float64, model=m), ("excitation_energies", "excitation_forces"))["excitation_forces"].detach().numpy()
    h, fd = 1e-5, np.zeros_like(F)
    for a in range(N):
        for k in range(3):
            e = []
            for dlt in (h, -h):
                p = s["pos"].copy(); p[a, k] += dlt
                with torch.no_grad():
                    e.append(float(be.forward(m, be.prepare_sample(dict(s, pos=p), "cpu", torch.float64, model=m), ("excitation_energies",))["excitation_energies"][0]))
            fd[a, k] = -(e[0] - e[1]) / (2 * h)
    assert np.abs(F).max() > 1e-6
    assert np.allclose(F, fd, atol=1e-6)


@pytest.mark.parametrize("backbone", ["newtonnet", "mace"])
def test_training_runs(backbone, tmp_path):
    from mlpui.data import NpyDataset
    rng = np.random.default_rng(5); data = [_sample(rng) for _ in range(4)]
    d = tmp_path / "tr"; d.mkdir()
    for key in ("z", "pos", "transition_charges", "transition_dipole", "excitation_energies", "excitation_forces"):
        np.save(d / f"{key}.npy", np.stack([r[key] for r in data]))
    cfg = TrainingConfig(epochs=2, batch_size=2, learning_rate=1e-3, dtype=torch.float64, device="cpu",
                         loss_weights={"transition_charges": 1.0, "excitation_energies": 1.0, "excitation_forces": 1.0})
    tr = Trainer("tensornet_transition", _cfg(backbone), cfg)
    hist = tr.fit(NpyDataset(d), NpyDataset(d))
    assert len(hist) == 2 and all(np.isfinite(list(r["train"].values())).all() for r in hist)


def test_default_backbone_and_validation():
    be = get_backend("tensornet_transition")
    cfg = _cfg("tensornet"); cfg.pop("backbone")
    m = be.build_model(be._config(cfg))
    assert m.backbone == "tensornet" and type(m.representation).__name__ == "TensorNet"
    with pytest.raises(ValueError):
        be._config(_cfg("newtonnet", atomic_dipoles=True))
    with pytest.raises(ValueError):
        be._config(_cfg("schnet"))
