"""Small, explicit configuration contract for the basic web interface."""
from pathlib import Path
import copy
import re

from mlpui.data import NpyDataset, NpyShards
from mlpui.backends import get_backend, registered_backends


def presets():
    from mlpui.web.prediction import DEFAULT_CONFIG
    return {**{backend.name: getattr(backend, "web_config", backend.default_config)()
               for backend in registered_backends() if backend.web_supported}, "uma": dict(DEFAULT_CONFIG)}


def backend_metadata():
    return {**{backend.name: backend.metadata() for backend in registered_backends() if backend.web_supported},
            "uma": {"label": "UMA (prediction only)", "training_targets": [],
                    "config_hint": "Native UMA-s-1p2: nonperiodic molecules, omol task, at least two atoms. Charge is total Q; spin is multiplicity (1 for an OMOL singlet). Optional charge/spin NPY files override these defaults. Input positions must convert to angstrom; outputs are eV and eV/angstrom."}}

def dataset(spec):
    options = copy.deepcopy(spec)
    directory = options.pop("directory")
    options.pop("dataset_id", None)
    options.pop("dataset_name", None)
    return (NpyShards if "shards" in options else NpyDataset)(directory, **options)


def saved_model_config(path):
    """model_config stored in an MLPUI checkpoint (tensors only, no code execution)."""
    import torch
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ValueError("Checkpoint file does not exist")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint.get("model_config") if isinstance(checkpoint, dict) else None
    return copy.deepcopy(config) if isinstance(config, dict) and config else None


def normalize(payload):
    from mlpui.training import TrainingConfig, configure_charge_head
    import torch
    value = copy.deepcopy(payload)
    if not isinstance(value, dict):
        raise ValueError("Expected a configuration object")
    if value.get("task_type") == "prediction":
        from mlpui.web.prediction import normalize_prediction
        return normalize_prediction(value)
    if value.get("family") in {b.name for b in registered_backends() if not b.web_supported}:
        raise ValueError("This backend does not support Web jobs")
    if value.get("family") == "uma":
        raise ValueError("Select UMA prediction to use UMA; training and evaluation are not supported")
    allowed = {"name", "family", "model_config", "training", "train", "validation", "test", "checkpoint", "task_type", "evaluation"}
    if value.keys() - allowed:
        raise ValueError("Unsupported configuration fields")
    value.setdefault("task_type", "training")
    if value["task_type"] not in ("training", "evaluation"):
        raise ValueError("Task type must be training or evaluation")
    evaluating = value["task_type"] == "evaluation"
    if evaluating and any(key in value for key in ("train", "validation", "test")):
        raise ValueError("Evaluation tasks use only the evaluation dataset")
    if not evaluating and "evaluation" in value:
        raise ValueError("Training tasks use train, validation and test datasets")
    value["name"] = str(value.get("name", "Training run")).strip()
    if not value["name"] or len(value["name"]) > 100:
        raise ValueError("Task name must contain 1–100 characters")
    if value.get("family") not in presets():
        raise ValueError("Select a registered model backend")
    if not isinstance(value.get("model_config"), dict) or not value["model_config"]:
        raise ValueError("Model configuration must be a nonempty JSON object")
    options = dict(value.get("training", {}))
    backend = get_backend(value["family"])
    if "loss_weights" not in options and hasattr(backend, "default_loss_weights"):
        options["loss_weights"] = backend.default_loss_weights()
    if value.get("checkpoint") and backend.name == "tensornet_transition":
        # Architecture comes from the checkpoint; the form's JSON is only a starting point.
        value["model_config"] = saved_model_config(value["checkpoint"]) or value.get("model_config")
    dtype = options.get("dtype", "float32")
    if dtype not in ("float32", "float64"):
        raise ValueError("Precision must be float32 or float64")
    TrainingConfig(**{**options, "dtype": getattr(torch, dtype)})
    value["training"] = options
    value["model_config"] = configure_charge_head(
        value["family"], value["model_config"], options.get("loss_weights", {}))
    for key in (("evaluation",) if evaluating else ("train", "validation", "test")):
        spec = value.get(key)
        if key in ("validation", "test") and not spec:
            value.pop(key, None)
            continue
        if not isinstance(spec, dict) or not spec.get("directory"):
            raise ValueError("A dataset directory is required")
        if spec.keys() - {"directory", "shards", "files", "gradients", "energy_scale", "length_scale",
                          "dataset_id", "dataset_name", "baseline_metadata"}:
            raise ValueError("Unsupported dataset fields")
        if "dataset_id" in spec and (not isinstance(spec["dataset_id"], str)
                                      or not re.fullmatch(r"[a-f0-9]{32}", spec["dataset_id"])):
            raise ValueError("Invalid managed dataset ID")
        if "dataset_name" in spec and (not isinstance(spec["dataset_name"], str)
                                        or not 1 <= len(spec["dataset_name"].strip()) <= 100):
            raise ValueError("Invalid managed dataset name")
        spec["directory"] = str(Path(spec["directory"]).expanduser().resolve())
        if "files" in spec and (not isinstance(spec["files"], dict) or
                                not all(isinstance(k, str) and isinstance(v, str) and v
                                        for k, v in spec["files"].items())):
            raise ValueError("File mapping must map field names to .npy filenames")
        if "gradients" in spec and not isinstance(spec["gradients"], bool):
            raise ValueError("gradients must be true or false")
        if "shards" in spec and (not isinstance(spec["shards"], list) or
                                 not all(isinstance(s, str) and s for s in spec["shards"])):
            raise ValueError("Group names must be a list of nonempty strings")
    if value.get("checkpoint"):
        checkpoint = Path(value["checkpoint"]).expanduser().resolve()
        if not checkpoint.is_file():
            raise ValueError("Checkpoint file does not exist")
        value["checkpoint"] = str(checkpoint)
    else:
        value.pop("checkpoint", None)
    if evaluating and not value.get("checkpoint"):
        raise ValueError("Evaluation requires an existing model checkpoint")
    def coordinate_files(spec):
        template = spec.get("files", {}).get("pos", "pos.npy")
        return {(Path(spec["directory"]) / template.format(shard=s)).resolve()
                for s in spec.get("shards", [""])}

    splits = [key for key in ("train", "validation", "test") if key in value]
    for i, first in enumerate(splits):
        for second in splits[i + 1:]:
            if coordinate_files(value[first]) & coordinate_files(value[second]):
                raise ValueError(f"{first} and {second} data must be separate")
    if options.get("early_stopping", False) and (evaluating or not value.get("validation")):
        raise ValueError("Early stopping requires training with a separate validation set")
    return value


def inspect_data(settings):
    result = {}
    if settings.get("task_type") == "prediction":
        data = dataset(settings["prediction"])
        fields = data.fields if isinstance(data, NpyShards) else data.arrays.keys()
        return {"prediction": {"samples": len(data), "groups": len(data.datasets) if isinstance(data, NpyShards) else 1,
                               "fields": sorted(fields), "first_atoms": len(data[0]["z"])}}
    labels = set(settings["training"].get("loss_weights", {"energy": 1, "forces": 1}))
    model_config = get_backend(settings["family"]).settings(settings["model_config"])
    if model_config.get("charge_constraint", False):
        labels.add("charge")
    if settings["family"] == "tensornet_transition":
        transition_config = get_backend(settings["family"])._config(model_config)
    for key in ("train", "validation", "test", "evaluation"):
        if key not in settings:
            continue
        data = dataset(settings[key])
        fields = data.fields if isinstance(data, NpyShards) else data.arrays.keys()
        missing = labels - fields
        if missing:
            raise ValueError(f"{key} missing labels: {', '.join(sorted(missing))}")
        parts = data.datasets if isinstance(data, NpyShards) else [data]
        if settings["family"] in ("tensornet_qmmm", "tensornet-ext"):
            from types import SimpleNamespace
            import torch
            backend = get_backend(settings["family"])
            config = backend.configure_targets(model_config, labels)
            required = {"mm_pos", "mm_charges"}
            if config["baseline"]["mode"] == "offline":
                required |= {"baseline_" + target for target in labels | {"energy"}}
            for part in parts:
                absent = required - part.arrays.keys()
                if absent:
                    raise ValueError(f"{key} missing QMMM inputs/baseline labels: {sorted(absent)}")
                if config["baseline"]["mode"] == "offline" and part.baseline_metadata != config["baseline"]:
                    raise ValueError(f"{key} baseline metadata does not match model configuration")
            for sample in data:
                backend.prepare_sample(sample, "cpu", torch.float64, model=SimpleNamespace(config=config))
            from mlpui.evaluation_artifacts import _validated_sidecars
            _validated_sidecars(data)
            if settings.get("checkpoint"):
                from mlpui.external_models import load_external_checkpoint
                load_external_checkpoint(settings["checkpoint"], family=settings["family"],
                                         model_config=config, device="cpu")
        transition = None
        if settings["family"] == "tensornet_transition":
            from mlpui.models.transition.init import dataset_summary
            backend = get_backend(settings["family"])
            notes = []
            if key == "train" and not settings.get("checkpoint"):
                transition_config, notes = backend.configure_from_data(transition_config, data)
            summary = dataset_summary(data)
            if transition_config["atom_index_embedding"] and (
                    not summary["fixed_order"] or summary["atoms"] != transition_config["atom_index_embedding"]):
                raise ValueError(f"{key}: atom order/count differs from the model "
                                 f"({transition_config['atom_index_embedding']} atoms, fixed ordering required)")
            if summary["states"] is not None and summary["states"] != transition_config["num_states"]:
                raise ValueError(f"{key}: labels have {summary['states']} states, model has "
                                 f"{transition_config['num_states']}")
            transition = {"atoms": summary["atoms"], "states": summary["states"], "model_adjustments": notes}
        result[key] = {"samples": len(data), "groups": len(parts),
                       "fields": sorted(fields), "first_atoms": len(data[0]["z"]),
                       "first_mm_points": len(data[0].get("mm_pos", []))}
        if transition is not None:
            result[key]["transition"] = transition
    return result
