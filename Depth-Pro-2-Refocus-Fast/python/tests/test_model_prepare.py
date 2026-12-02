"""Verify Large's sequence and static-shape adaptations with tiny real graphs."""

from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

import cv2
import numpy as np
import onnx

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from model_setup.prepare_model import _canonicalize_gelu, _lower_sequence_halves, _specialize_large_shapes


def model_from(nodes, inputs, outputs, initializers=()):
    graph = onnx.helper.make_graph(nodes, "large_preparation_regression", inputs, outputs,
                                   initializer=list(initializers))
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 18)])
    model.ir_version = 8
    return model


class LargePreparationTests(unittest.TestCase):
    def native_forward(self, model, values):
        engine = getattr(cv2.dnn, "ENGINE_OPENCV", getattr(cv2.dnn, "ENGINE_NEW", None))
        if engine is None:
            self.skipTest("OpenCV 5 native DNN is required for this regression.")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.onnx"
            onnx.checker.check_model(model)
            onnx.save(model, path)
            net = cv2.dnn.readNetFromONNX(str(path), engine)
            net.setInput(values)
            return net.forward()

    def test_sequence_lowering_preserves_both_halves_in_native_dnn(self):
        tensors = [onnx.numpy_helper.from_array(np.array(value, np.int64), name)
                   for name, value in (("chunk", 2), ("zero", 0), ("one", 1))]
        nodes = [
            onnx.helper.make_node("SplitToSequence", ["pixels", "chunk"], ["sequence"],
                                  axis=-1, keepdims=1, name="split"),
            onnx.helper.make_node("SequenceAt", ["sequence", "zero"], ["left"], name="left_getter"),
            onnx.helper.make_node("SequenceAt", ["sequence", "one"], ["right"], name="right_getter"),
            onnx.helper.make_node("Concat", ["right", "left"], ["output"], axis=-1),
        ]
        model = model_from(nodes,
            [onnx.helper.make_tensor_value_info("pixels", onnx.TensorProto.FLOAT, [1, 4])],
            [onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, 4])], tensors)
        self.assertEqual(_lower_sequence_halves(model, onnx, expected_count=1), 1)
        result = self.native_forward(model, np.array([[1, 2, 3, 4]], np.float32))
        np.testing.assert_array_equal(result, [[3, 4, 1, 2]])

    def test_unexpected_sequence_index_is_rejected(self):
        nodes = [onnx.helper.make_node("SplitToSequence", ["x", "chunk"], ["sequence"],
                                       axis=-1, keepdims=1, name="split")]
        model = model_from(nodes,
            [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 4])],
            [onnx.helper.make_tensor_value_info("sequence", onnx.TensorProto.FLOAT, [1, 4])],
            [onnx.numpy_helper.from_array(np.array(2, np.int64), "chunk")])
        with self.assertRaisesRegex(ValueError, "exactly two consumed halves"):
            _lower_sequence_halves(model, onnx, expected_count=1)

    def test_shape_specialization_runs_at_each_requested_resolution(self):
        tensors = [onnx.numpy_helper.from_array(np.array(value, np.int64), name)
                   for name, value in (("indices", [2, 3]), ("one", [1]), ("axes", [1]))]
        nodes = [
            onnx.helper.make_node("Shape", ["pixel_values"], ["shape"]),
            onnx.helper.make_node("Cast", ["shape"], ["shape32"], to=onnx.TensorProto.INT32),
            onnx.helper.make_node("Gather", ["shape32", "indices"], ["hw32"], axis=0),
            onnx.helper.make_node("CastLike", ["hw32", "shape"], ["hw64"]),
            onnx.helper.make_node("Concat", ["one", "hw64"], ["target"], axis=0),
            onnx.helper.make_node("ReduceMean", ["pixel_values", "axes"], ["average"], keepdims=0),
            onnx.helper.make_node("Reshape", ["average", "target"], ["depth_meters"]),
        ]
        for size in ((64, 32), (96, 64)):
            with self.subTest(size=size):
                width, height = size
                model = model_from(nodes,
                    [onnx.helper.make_tensor_value_info("pixel_values", onnx.TensorProto.FLOAT,
                                                       [1, 3, "height", "width"])],
                    [onnx.helper.make_tensor_value_info("depth_meters", onnx.TensorProto.FLOAT,
                                                       [1, "height", "width"])], tensors)
                prepared, folded = _specialize_large_shapes(model, onnx, size)
                self.assertGreater(folded.get("Shape", 0), 0)
                dimensions = [d.dim_value for d in prepared.graph.input[0].type.tensor_type.shape.dim]
                self.assertEqual(dimensions, [1, 3, height, width])
                values = np.arange(3 * height * width, dtype=np.float32).reshape(1, 3, height, width)
                np.testing.assert_allclose(self.native_forward(prepared, values), values.mean(axis=1))

    def test_gelu_constants_may_be_interspersed_nodes(self):
        def constant(name, value):
            return onnx.helper.make_node("Constant", [], [name],
                value=onnx.numpy_helper.from_array(np.array(value, np.float32)))
        nodes = [
            constant("sqrt2", 2**0.5),
            onnx.helper.make_node("Div", ["pixels", "sqrt2"], ["scaled"]),
            onnx.helper.make_node("Erf", ["scaled"], ["erf"]),
            constant("one", 1),
            onnx.helper.make_node("Add", ["erf", "one"], ["plus_one"]),
            constant("half", 0.5),
            onnx.helper.make_node("Mul", ["half", "plus_one"], ["halved"]),
            onnx.helper.make_node("Mul", ["pixels", "halved"], ["output"]),
        ]
        model = model_from(nodes,
            [onnx.helper.make_tensor_value_info("pixels", onnx.TensorProto.FLOAT, [1, 4])],
            [onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, 4])])
        self.assertEqual(_canonicalize_gelu(model, onnx, expected_count=1), 1)
        values = np.array([[-2, -1, 1, 2]], np.float32)
        result = self.native_forward(model, values)
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_allclose(result, [[-0.0455003, -0.1586553, 0.8413447, 1.9544997]], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
