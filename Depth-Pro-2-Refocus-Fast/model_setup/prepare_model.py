"""Prepare the pinned community Depth Pro 2 Large ONNX export for OpenCV's native DNN importer.

OpenCV 5.0 and 5.1 can crash while recognizing the export's GELU pattern.
Regrouping the two multiplications gives the importer its expected pattern,
without changing the GELU equation, learned parameters, or model precision.
This export also needs ordinary tensor splits and constant shape/dtype bookkeeping
at a selected resolution. These adaptations preserve learned initializer bytes.
The original download is retained alongside each prepared, checksummed graph.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

from .download import MODEL_SHA256


# Accept only the inspected FP32 Large bytes, never a similarly named graph.
SOURCE_SHA256 = MODEL_SHA256
# Keep the cache format used by the validated Large preparation.
LARGE_PREPARATION_VERSION = 2
EXPECTED_GELU_COUNT = 24


def _sha256(path: Path) -> str:
    """Hash a model in chunks so checking a cached graph uses little memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _constant_arrays(model: Any, onnx: Any) -> dict[str, Any]:
    """Read small constants without materializing copies of learned matrices."""
    values = {
        tensor.name: onnx.numpy_helper.to_array(tensor)
        for tensor in model.graph.initializer
        if math.prod(tensor.dims) < 2_000_000
    }
    for node in model.graph.node:
        if node.op_type == "Constant":
            attributes = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            if "value" in attributes:
                values[node.output[0]] = onnx.numpy_helper.to_array(attributes["value"])
    return values


def _canonicalize_gelu(model: Any, onnx: Any, expected_count: int = EXPECTED_GELU_COUNT) -> int:
    """Validate and regroup all GELU sites in a known export.

    The exporter writes ``x * (0.5 * (1 + erf(x / sqrt(2))))``. OpenCV's
    recognizer expects ``(x * (1 + erf(x / sqrt(2)))) * 0.5``. Both use the
    exact GELU equation; moving a power-of-two factor introduces no intentional
    numerical approximation. Full-network parity is checked separately.
    """
    # Name lookups make dataflow checks explicit rather than trusting positions.
    constants = _constant_arrays(model, onnx)
    nodes = list(model.graph.node)
    producers = {output: node for node in nodes for output in node.output}
    consumers: dict[str, list[Any]] = {}
    for node in nodes:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    changes = []

    def is_scalar(name: str, expected: float) -> bool:
        value = constants.get(name)
        if value is None:
            return False
        # Require one numeric value, rejecting a similarly named tensor input.
        return value.size == 1 and abs(float(value.reshape(-1)[0]) - expected) < 1e-6

    def find_consumer(name: str, operation: str, required: Any) -> Any:
        candidates = [
            node for node in consumers.get(name, [])
            if node.op_type == operation and len(node.input) == 2 and required(node)
        ]
        if len(candidates) != 1:
            raise ValueError(f"Unexpected or ambiguous {operation} in the GELU dataflow.")
        return candidates[0]

    for erf in nodes:
        if erf.op_type != "Erf":
            continue
        # Large intersperses Constant nodes; follow tensor edges rather than adjacency.
        div = producers.get(erf.input[0]) if len(erf.input) == 1 else None
        if (
            div is None or div.op_type != "Div" or len(div.input) != 2
            or len(div.output) != 1 or len(erf.output) != 1
            or not is_scalar(div.input[1], 2.0**0.5)
        ):
            raise ValueError("Unexpected GELU dataflow in the ONNX model.")
        x = div.input[0]
        add = find_consumer(erf.output[0], "Add", lambda n: any(is_scalar(s, 1.0) for s in n.input))
        half_mul = find_consumer(add.output[0], "Mul", lambda n: any(is_scalar(s, 0.5) for s in n.input))
        output_mul = find_consumer(half_mul.output[0], "Mul", lambda n: x in n.input)
        if any(len(node.output) != 1 for node in (add, half_mul, output_mul)):
            raise ValueError("Unexpected GELU output arity in the ONNX model.")
        halves = [name for name in half_mul.input if is_scalar(name, 0.5)]
        if len(halves) != 1:
            raise ValueError("The GELU half multiplier is missing or ambiguous.")
        # Collect edits first; a bad later block leaves the in-memory graph intact.
        changes.append((half_mul, output_mul, x, add.output[0], halves[0]))

    if len(changes) != expected_count:
        raise ValueError(
            f"Expected {expected_count} GELU expressions, found {len(changes)}."
        )
    for half_mul, output_mul, x, addition, half in changes:
        # Preserve node/output names so every downstream connection stays valid.
        del half_mul.input[:]
        half_mul.input.extend([x, addition])
        del output_mul.input[:]
        output_mul.input.extend([half_mul.output[0], half])
    return len(changes)


def _lower_sequence_halves(model: Any, onnx: Any, expected_count: int = 96) -> int:
    """Replace Large's two-half tensor sequences with ordinary ONNX Split nodes."""
    import numpy as np

    constants = _constant_arrays(model, onnx)
    consumers: dict[str, list[Any]] = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    replacements = {}
    removed = set()
    additions = []
    for node in model.graph.node:
        if node.op_type != "SplitToSequence":
            continue
        attributes = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if (
            len(node.input) != 2 or len(node.output) != 1
            or attributes.get("axis") != -1 or attributes.get("keepdims", 1) != 1
        ):
            raise ValueError("Unexpected tensor-sequence split in the Large ONNX model.")
        value = constants.get(node.input[1])
        if value is None or value.size != 1:
            raise ValueError("Large's sequence chunk size must be a constant scalar.")
        chunk = int(value.reshape(-1)[0])
        if chunk <= 0 or float(value.reshape(-1)[0]) != chunk:
            raise ValueError("Invalid Large sequence chunk size.")
        getters = consumers.get(node.output[0], [])
        indexed = {}
        for getter in getters:
            if getter.op_type != "SequenceAt" or len(getter.input) != 2 or len(getter.output) != 1:
                raise ValueError("Large's tensor sequence has an unexpected consumer.")
            index_value = constants.get(getter.input[1])
            if index_value is None or index_value.size != 1:
                raise ValueError("Large's sequence index must be constant.")
            index = int(index_value.reshape(-1)[0])
            if index in indexed:
                raise ValueError("Duplicate Large sequence index.")
            indexed[index] = getter
        if sorted(indexed) != [0, 1] or len(getters) != 2:
            raise ValueError("Expected exactly two consumed halves in each Large tensor sequence.")
        split_name = node.name + "_opencv_splits"
        if split_name in constants:
            raise ValueError("Large split constant name collides with the graph.")
        additions.append(onnx.numpy_helper.from_array(np.array([chunk, chunk], np.int64), split_name))
        replacements[node.name] = onnx.helper.make_node(
            "Split", [node.input[0], split_name],
            [indexed[0].output[0], indexed[1].output[0]],
            axis=-1, name=node.name + "_opencv",
        )
        removed.update(getter.name for getter in getters)
    if len(replacements) != expected_count:
        raise ValueError(f"Expected {expected_count} Large sequence splits, found {len(replacements)}.")
    # Preserve topological order and reuse SequenceAt output names for all consumers.
    nodes = [replacements.get(node.name, node) for node in model.graph.node if node.name not in removed]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend(additions)
    if any(node.op_type in ("SplitToSequence", "SequenceAt") for node in model.graph.node):
        raise ValueError("Unresolved sequence operations remain in the Large ONNX model.")
    return len(replacements)


def _specialize_large_shapes(model: Any, onnx: Any, input_size: tuple[int, int]) -> tuple[Any, dict[str, int]]:
    """Fold constant shape bookkeeping using ONNX's own NumPy reference evaluator.

    OpenCV's native engine currently rejects mixed integer types in some of the
    dynamic export's shape concatenations. Specializing its image size resolves
    that bookkeeping. No learned matrix participates in constant evaluation.
    """
    import numpy as np
    from onnx.reference import ReferenceEvaluator

    width, height = input_size
    for value in model.graph.input:
        if value.name == "pixel_values":
            for dimension, extent in zip(value.type.tensor_type.shape.dim, (1, 3, height, width)):
                dimension.ClearField("dim_param")
                dimension.dim_value = extent
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False, data_prop=True)
    shapes = {}
    dtypes = {}
    for value in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
        tensor_type = value.type.tensor_type
        if tensor_type.elem_type:
            dtypes[value.name] = tensor_type.elem_type
        if tensor_type.HasField("shape") and all(d.HasField("dim_value") for d in tensor_type.shape.dim):
            shapes[value.name] = tuple(d.dim_value for d in tensor_type.shape.dim)
    for tensor in model.graph.initializer:
        shapes[tensor.name] = tuple(tensor.dims)
        dtypes[tensor.name] = tensor.data_type
    constants = {
        tensor.name: onnx.numpy_helper.to_array(tensor)
        for tensor in model.graph.initializer
        if not tensor.name.startswith("model.") and math.prod(tensor.dims) < 1_000_000
    }
    retained = []
    additions = []
    counts: dict[str, int] = {}
    for node in model.graph.node:
        values = None
        if node.op_type == "Shape" and node.input[0] in shapes:
            attributes = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            extent = shapes[node.input[0]][attributes.get("start", 0) : attributes.get("end")]
            values = [np.array(extent, np.int64)]
        elif node.op_type == "CastLike" and node.input[1] in dtypes:
            # The second input supplies only a dtype; an explicit Cast is equivalent.
            node = onnx.helper.make_node(
                "Cast", [node.input[0]], list(node.output),
                to=dtypes[node.input[1]], name=node.name + "_explicit_dtype",
            )
        if values is None and all(not name or name in constants for name in node.input):
            try:
                result = ReferenceEvaluator(node, opsets={"": 18}).run(
                    None, {name: constants[name] for name in node.input if name}
                )
                # Bound preparation memory; unsupported or large expressions stay in the graph.
                if all(isinstance(value, np.ndarray) and value.size < 2_000_000 for value in result):
                    values = result
            except Exception:
                # Evaluation support is optional for any one constant-only operation.
                pass
        if values is None:
            retained.append(node)
            continue
        for name, value in zip(node.output, values):
            value = np.asarray(value)
            constants[name] = value
            dtypes[name] = onnx.helper.np_dtype_to_tensor_dtype(value.dtype)
            shapes[name] = value.shape
            additions.append(onnx.numpy_helper.from_array(value, name))
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    model.graph.initializer.extend(additions)
    del model.graph.node[:]
    model.graph.node.extend(retained)
    # Symbolic annotations from the original graph no longer describe this specialization.
    del model.graph.value_info[:]
    for value in model.graph.output:
        for dimension, extent in zip(value.type.tensor_type.shape.dim, (1, height, width)):
            dimension.ClearField("dim_param")
            dimension.dim_value = extent
    return model, counts


def prepare_for_opencv(source: Path, *, input_size: tuple[int, int] = (960, 640)) -> Path:
    """Return a verified, cached OpenCV-compatible copy of the pinned model.

    ``onnx`` is needed only to prepare or repair the cache. Loading an already
    prepared graph in the application continues to use only OpenCV DNN.
    Unknown source bytes fail before the native importer can inspect them.
    """
    source = Path(source).expanduser().resolve()
    # Check the immutable source even when a prepared graph is already cached.
    source_hash = _sha256(source)
    if source_hash != SOURCE_SHA256:
        raise ValueError(
            "The Depth Pro 2 Large ONNX download has an unexpected SHA-256 checksum: "
            f"{source_hash}; it does not match the pinned FP32 Large export."
        )
    expected_count = EXPECTED_GELU_COUNT
    version = LARGE_PREPARATION_VERSION
    if (len(input_size) != 2 or any(not isinstance(n, int) or n <= 0 or n % 32 for n in input_size)):
        raise ValueError("Large ONNX input width and height must be positive multiples of 32.")
    width, height = input_size
    prepared = source.with_name(f"{source.stem}-{height}x{width}.opencv-gelu-v{version}{source.suffix}")
    metadata_path = prepared.with_suffix(prepared.suffix + ".json")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            metadata.get("preparation_version") == version
            and metadata.get("source_sha256") == source_hash
            and metadata.get("gelu_sites") == expected_count
            and metadata.get("input_size") == list(input_size)
            and metadata.get("sequence_splits") == 96
            and metadata.get("prepared_sha256") == _sha256(prepared)
        ):
            return prepared
    except (OSError, ValueError, TypeError, AttributeError):
        # Missing, stale, or damaged cache files are regenerated from the source.
        pass

    try:
        import onnx
    except ImportError as error:
        raise RuntimeError(
            "Preparing Depth Pro 2 for OpenCV needs the 'onnx' package. "
            "Install requirements-setup.txt, then retry."
        ) from error

    model = onnx.load(str(source))
    onnx.checker.check_model(model)
    count = _canonicalize_gelu(model, onnx, expected_count)
    sequence_count = _lower_sequence_halves(model, onnx)
    model, fold_counts = _specialize_large_shapes(model, onnx, input_size)
    # Catch a malformed rewrite before publishing either prepared cache file.
    onnx.checker.check_model(model)
    model_fd, model_temp_name = tempfile.mkstemp(
        prefix=f".{prepared.stem}-", suffix=".onnx", dir=source.parent
    )
    os.close(model_fd)
    model_temp = Path(model_temp_name)
    metadata_temp: Path | None = None
    try:
        onnx.save_model(model, str(model_temp))
        metadata = {
            "preparation_version": version,
            "source_sha256": source_hash,
            "prepared_sha256": _sha256(model_temp),
            "gelu_sites": count,
            "transformation": "regroup_exact_gelu_half_multiplication",
            "weights_modified": False,
            "precision_modified": False,
        }
        metadata.update({"input_size": list(input_size), "sequence_splits": sequence_count,
                         "constant_folding": fold_counts,
                         "transformation": "exact_gelu_regroup_sequence_lowering_static_shape_fold"})
        # Stage both files before replacing the cache; failed export leaves it intact.
        metadata_fd, metadata_temp_name = tempfile.mkstemp(
            prefix=f".{prepared.stem}-", suffix=".json", dir=source.parent
        )
        metadata_temp = Path(metadata_temp_name)
        with os.fdopen(metadata_fd, "w", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(model_temp, prepared)
        # A crash between replacements is detected by the hash on the next call.
        os.replace(metadata_temp, metadata_path)
    finally:
        model_temp.unlink(missing_ok=True)
        if metadata_temp is not None:
            metadata_temp.unlink(missing_ok=True)
    return prepared
