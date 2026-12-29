import torch
import os
from model import load_inference_model
from config import DEVICE

"""
Usage:
    python export.py
This will produce 'retinanet.onnx' in the 'outputs/' directory.
Supply 'outputs/best_model_79.pth' or the training output 'outputs/best_model.pth'.
"""


def export_onnx_model(onnx_path="outputs/retinanet.onnx", input_size=640):
    # 1. Create the model and load weights.
    model = load_inference_model()

    # 2. Create a dummy input of the correct size.
    #    RetinaNet typically expects (N, 3, H, W). Here we use 1x3x640x640.
    dummy_input = torch.randn(1, 3, input_size, input_size, device=DEVICE)

    # 3. Export the model to ONNX format.
    # Use the TorchScript exporter for Torchvision's variable detection counts.
    # The newer default exporter cannot capture this Python control flow.
    torch.onnx.export(
        model,  # model
        dummy_input,  # input
        onnx_path,  # where to save
        input_names=["images"],  # name the input tensor
        output_names=["boxes", "scores", "labels"],  # typical RetinaNet raw outputs
        opset_version=18,
        dynamo=False,
        do_constant_folding=True,  # fold constant ops
        export_params=True,  # store the trained parameter weights
    )
    print(f"Model exported to {onnx_path}")


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    export_onnx_model()
