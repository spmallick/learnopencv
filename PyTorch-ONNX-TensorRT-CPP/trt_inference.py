from pytorch_model import preprocess_image, postprocess
import torch
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np
try:
    import tensorrt as trt
except ModuleNotFoundError as exc:
    if exc.name != "tensorrt":
        raise
    # NVIDIA also ships the 8.6 bindings as a separate wheel.
    import tensorrt_bindings as trt


ONNX_FILE_PATH = "resnet50.onnx"
# logger to capture errors, warnings, and other information during the build and inference phases
TRT_LOGGER = trt.Logger()


def build_engine(onnx_file_path):
    # initialize TensorRT engine and parse ONNX model
    builder = trt.Builder(TRT_LOGGER)
    # The ONNX file includes its batch dimension (1, 3, 224, 224).
    # TensorRT 8's parser requires an explicit-batch network.
    explicit = int(trt.__version__.split(".")[0]) >= 8
    if explicit:
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    else:
        network = builder.create_network()
    parser = trt.OnnxParser(network, TRT_LOGGER)

    if explicit:
        config = builder.create_builder_config()
        if hasattr(config, "set_memory_pool_limit"):
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        else:
            config.max_workspace_size = 1 << 30
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
    else:
        builder.max_workspace_size = 1 << 30
        builder.max_batch_size = 1
        if builder.platform_has_fast_fp16:
            builder.fp16_mode = True

    # parse ONNX
    with open(onnx_file_path, 'rb') as model:
        print('Beginning ONNX file parsing')
        if not parser.parse(model.read()):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise ValueError("ONNX parsing failed: " + "\n".join(errors))
    print('Completed parsing of ONNX file')

    # generate TensorRT engine optimized for the target platform
    print('Building an engine...')
    engine = builder.build_engine(network, config) if explicit else builder.build_cuda_engine(network)
    if engine is None:
        raise RuntimeError("Failed to build TensorRT engine")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("Failed to create TensorRT execution context")
    print("Completed creating Engine")
    return engine, context


def main():
    # initialize TensorRT engine and parse ONNX model
    engine, context = build_engine(ONNX_FILE_PATH)
    # Use the engine's binding order even for older exports with different names.
    if engine.num_bindings != 2 or engine.binding_is_input(0) == engine.binding_is_input(1):
        raise ValueError("Expected one input and one output")
    input_idx = 0 if engine.binding_is_input(0) else 1
    output_idx = 1 - input_idx
    if any(engine.get_binding_dtype(i) != trt.float32 for i in range(2)):
        raise ValueError("Expected float32 input and output")
    input_shape = engine.get_binding_shape(input_idx)
    output_shape = engine.get_binding_shape(output_idx)
    if trt.volume(input_shape) != 3 * 224 * 224 or trt.volume(output_shape) != 1000:
        raise ValueError("Expected a single 224 x 224 image and 1000 class scores")

    # Page-locked host buffers are required for asynchronous copies.
    host_input = cuda.pagelocked_empty(trt.volume(input_shape), dtype=np.float32)
    host_input[:] = preprocess_image("turkish_coffee.jpg").numpy().ravel()
    host_output = cuda.pagelocked_empty(trt.volume(output_shape), dtype=np.float32)
    device_input = cuda.mem_alloc(host_input.nbytes)
    device_output = cuda.mem_alloc(host_output.nbytes)
    bindings = [None, None]
    bindings[input_idx], bindings[output_idx] = int(device_input), int(device_output)

    stream = cuda.Stream()
    cuda.memcpy_htod_async(device_input, host_input, stream)
    if int(trt.__version__.split(".")[0]) < 8:
        ok = context.execute_async(batch_size=1, bindings=bindings, stream_handle=stream.handle)
    else:
        ok = context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)
    if not ok:
        raise RuntimeError("TensorRT inference failed")
    cuda.memcpy_dtoh_async(host_output, device_output, stream)
    stream.synchronize()

    # postprocess results
    output_data = torch.from_numpy(host_output).reshape(1, -1)
    postprocess(output_data)


if __name__ == '__main__':
    main()
