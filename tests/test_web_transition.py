"""Web UI support for the tensornet_transition family: train, evaluate, predict."""
import json
import threading
from io import BytesIO
from urllib.request import Request, urlopen

import numpy as np
import pytest
import torch

from mlpui.backends import get_backend
from mlpui.data import NpyDataset
from mlpui.training import Trainer, TrainingConfig
from mlpui.web.config import backend_metadata, inspect_data, normalize, presets
from mlpui.web.server import make_server
from test_web import wait_job

Z = np.array([6, 6, 8, 7, 1, 1, 6, 8])
S = 3
SMALL = dict(embedding_dimension=16, num_layers=1, num_rbf=8, cutoff_upper=3.0, max_num_neighbors=32)
WEIGHTS = {"transition_charges": 1.0, "transition_dipole": 0.1, "excitation_energies": 1.0}


def write_split(d, frames=6, seed=0, z=Z, forces=False):
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True)
    pos = rng.normal(scale=0.1, size=(frames, len(z), 3))
    pos[:, :, 0] += np.arange(len(z)) * 1.3
    t = pos[:, -1, 0] - pos[:, -1, 0].mean()
    base = rng.normal(size=(len(z), S))
    base -= base.mean(0)
    q = base[None] * (1 + 0.2 * t)[:, None, None]
    q *= rng.choice([-1., 1.], size=(frames, 1, S))           # arbitrary phase per frame/state
    np.save(d / "z.npy", np.repeat(z[None], frames, 0))
    np.save(d / "pos.npy", pos)
    np.save(d / "transition_charges.npy", q)
    np.save(d / "transition_dipole.npy", np.einsum("fns,fnx->fsx", q, pos))
    np.save(d / "excitation_energies.npy", np.stack([2.0 + 0.2 * t, 2.4 - 0.1 * t, 3.0 + 0 * t], 1))
    if forces:
        np.save(d / "excitation_forces.npy", rng.normal(scale=0.05, size=pos.shape))
    return d


def web_config():
    return {**presets()["tensornet_transition"], **SMALL}


def test_presets_and_metadata():
    config = presets()["tensornet_transition"]
    assert config["diabatic_states"] > config["num_states"] and config["atom_index_embedding"] > 0
    meta = backend_metadata()["tensornet_transition"]
    assert meta["prediction"] is True
    assert set(meta["training_targets"]) >= set(WEIGHTS) | {"excitation_forces"}
    assert set(meta["default_loss_weights"]) == set(WEIGHTS)


def test_configure_from_data_and_atom_order(tmp_path):
    backend = get_backend("tensornet_transition")
    data = NpyDataset(write_split(tmp_path / "ok"))
    config, notes = backend.configure_from_data(web_config(), data)
    assert (config["num_states"], config["atom_index_embedding"], config["diabatic_states"]) == (S, len(Z), 6)
    assert len(notes) == 2
    # Ragged/varied ordering is rejected when the index embedding is used.
    d = write_split(tmp_path / "shuffled")
    z = np.load(d / "z.npy")
    z[1] = z[1][::-1]
    np.save(d / "z.npy", z)
    with pytest.raises(ValueError, match="same atoms in the same order"):
        backend.configure_from_data(web_config(), NpyDataset(d))
    # Without index embedding / diabatic head nothing is ordering dependent.
    plain = {**web_config(), "atom_index_embedding": 0, "diabatic_states": 0}
    assert backend.configure_from_data(plain, NpyDataset(d))[0]["atom_index_embedding"] == 0


def test_fit_initializes_diabatic_head_from_data(tmp_path):
    backend = get_backend("tensornet_transition")
    data = NpyDataset(write_split(tmp_path / "train", frames=8))
    config, _ = backend.configure_from_data(web_config(), data)
    cfg = TrainingConfig(epochs=1, batch_size=4, dtype=torch.float64, loss_weights=WEIGHTS, test_interval=10**6)
    trainer = Trainer("tensornet_transition", config, cfg)
    trainer.fit(data)
    assert trainer.data_initialization["diabatic_init"] == "templates+residual_pca"
    mean = np.load(tmp_path / "train" / "excitation_energies.npy").mean(0)
    assert np.allclose(trainer.data_initialization["energy_offsets"][:S], mean)
    # A manual init_diabatic is respected (run scripts) and a checkpoint is never re-initialised.
    other = Trainer("tensornet_transition", config, cfg)
    other.model.init_diabatic(torch.zeros(len(Z), config["diabatic_states"]), torch.arange(config["diabatic_states"]) * 1.)
    other.fit(data)
    assert other.data_initialization is None


def test_normalize_and_preview(tmp_path):
    train, valid = write_split(tmp_path / "train"), write_split(tmp_path / "valid", seed=1)
    payload = {"name": "transition", "family": "tensornet_transition", "model_config": web_config(),
               "training": {"epochs": 1, "batch_size": 2}, "train": {"directory": str(train)},
               "validation": {"directory": str(valid)}}
    value = normalize(payload)
    assert value["training"]["loss_weights"] == get_backend("tensornet_transition").default_loss_weights()
    preview = inspect_data(value)
    assert preview["train"]["transition"]["states"] == S
    assert preview["validation"]["transition"]["atoms"] == len(Z)
    payload["training"]["loss_weights"] = {"energy": 1.0}
    with pytest.raises(ValueError):
        normalize(payload)


def _post(base, payload):
    request = Request(base + "/api/jobs", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urlopen(request) as response:
        assert response.status == 201
        return json.load(response)


@pytest.mark.integration
def test_http_train_evaluate_predict(tmp_path):
    train = write_split(tmp_path / "train", frames=8, forces=True)
    test = write_split(tmp_path / "test", frames=4, seed=2, forces=True)
    server = make_server(tmp_path / "runs", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    weights = {**WEIGHTS, "excitation_forces": 1.0}
    try:
        job = _post(base, {"name": "train", "family": "tensornet_transition", "model_config": web_config(),
                           "training": {"epochs": 2, "batch_size": 4, "loss_weights": weights},
                           "train": {"directory": str(train)}})
        state = wait_job(server.manager, job["id"])
        assert state["status"] == "completed", state
        assert {"transition_charges", "excitation_forces"} <= set(state["history"][-1]["train"])
        model = state["checkpoint"]
        saved = torch.load(model, map_location="cpu", weights_only=True)["model_config"]
        assert (saved["num_states"], saved["atom_index_embedding"]) == (S, len(Z))

        job = _post(base, {"task_type": "evaluation", "name": "eval", "family": "tensornet_transition",
                           "model_config": web_config(), "checkpoint": model, "evaluation": {"directory": str(test)},
                           "training": {"loss_weights": {key: 1 for key in weights}}})
        state = wait_job(server.manager, job["id"])
        assert state["status"] == "completed", state
        metrics = state["evaluation"]["metrics"]
        assert metrics["transition_charges"]["count"] == 4 * len(Z) * S
        assert set(state["evaluation"]["plots"]) == set(weights)
        assert "artifacts" not in state["evaluation"]
        with urlopen(base + f"/api/jobs/{job['id']}/plots/transition_charges.png") as response:
            assert response.read()[:4] == b"\x89PNG"

        job = _post(base, {"task_type": "prediction", "name": "predict", "family": "tensornet_transition",
                           "checkpoint": model, "prediction": {"directory": str(test), "files": {"z": "z.npy", "pos": "pos.npy"}},
                           "training": {"device": "cpu"}})
        state = wait_job(server.manager, job["id"])
        assert state["status"] == "completed", state
        assert state["prediction"]["files"] == ["transition_charges.npy", "transition_dipole.npy",
                                                "excitation_energies.npy", "excitation_forces.npy", "offsets.npy"]
        arrays = {}
        for name in state["prediction"]["files"]:
            with urlopen(base + f"/api/jobs/{job['id']}/{name}") as response:
                arrays[name] = np.load(BytesIO(response.read()))
        assert arrays["transition_charges.npy"].shape == (4 * len(Z), S)
        assert arrays["transition_dipole.npy"].shape == (4, S, 3)
        assert arrays["excitation_energies.npy"].shape == (4, S)
        assert arrays["excitation_forces.npy"].shape == (4 * len(Z), 3)
        assert arrays["offsets.npy"].tolist() == [0, 8, 16, 24, 32]
        q = arrays["transition_charges.npy"].reshape(4, len(Z), S)
        assert np.allclose(q.sum(1), 0, atol=1e-5)                    # neutral transition densities
        pos = np.load(test / "pos.npy")
        assert np.allclose(np.einsum("fns,fnx->fsx", q, pos), arrays["transition_dipole.npy"], atol=1e-4)
        # Different atom count is rejected before a job starts.
        bad = write_split(tmp_path / "bad", frames=2, z=Z[:-1])
        with pytest.raises(ValueError, match="atom ordering"):
            normalize({"task_type": "prediction", "family": "tensornet_transition", "checkpoint": model,
                       "prediction": {"directory": str(bad)}})
    finally:
        server.shutdown()
        server.manager.close()
        server.server_close()
        server.lease.close()
