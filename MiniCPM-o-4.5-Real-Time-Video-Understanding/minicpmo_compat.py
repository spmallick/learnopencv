"""Run the pinned MiniCPM-o 4.5 duplex example with Transformers 5.27.1.

Only this notebook's single-GPU streaming path is covered. The downloaded
snapshot and installed libraries remain unchanged.
"""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import transformers
from transformers.dynamic_module_utils import get_class_from_dynamic_module


# openbmb/MiniCPM-o-4_5 at fb09628e98b1f55d8d5b863e0eccfcdd11bff499.
# Verify the Python modules, the configuration files that select them and the
# speech model definition before loading any code from the snapshot.
_FILES = {
    "configuration_minicpmo.py": "b0c56c192d4aa57d3dc358338a4a93413b8b68e7c7a7c5b82a5af35afab1d86a",
    "modeling_minicpmo.py": "25359f891d1aa81de16b51a24a97b8c8262b83ce3920c36b92be441fde8e4282",
    "modeling_navit_siglip.py": "1a40a58cb7dfa93f723685f860d1cf3caf3a0ecf52b7904db0c4007aacd1536f",
    "processing_minicpmo.py": "3a1f017339b92c2fa768d7737db76cc4689d2280b68a71866b06f7dedc8ac1c2",
    "tokenization_minicpmo_fast.py": "c9c71d0d7ef0c113829e2d810619c9e0a69cffe04c732c4d80599b40a33bc7bf",
    "utils.py": "0372698343830d4a96524f56a91a8cabf628fd7c57dde8b25db43eed1f6042c1",
    "config.json": "b0c03cf9f0cfc1178ade50e4ba62727ca7a77aa6a6a71eda6668d8f289e96c1d",
    "preprocessor_config.json": "10350f12d5636b24e19265d72c5543b462251f54ca18afaa147f6f2ece9591e0",
    "tokenizer_config.json": "cb1325fdb3b0b9f38b64607399d3e163fbe32bf49c273c229755a0dbce83f813",
    "assets/token2wav/flow.yaml": "723295d37bf11f5f1b896ca4f2f4c81ebc2fbb3e51b753c2507ef8461c751486",
}


def _adapt(name, text):
    if name == "modeling_minicpmo.py":
        # The current loader expects post_init after all child modules exist.
        text = text.replace(
            "    def init_streaming_processor(self):",
            "        self.post_init()\n\n    def init_streaming_processor(self):",
        )
        # Whisper now updates the cache passed to attention in place and
        # returns only its output and attention weights.
        text = text.replace(
            "hidden_states, attn_weights, past_key_values = self.self_attn(",
            "hidden_states, attn_weights = self.self_attn(",
        )
        text = text.replace("            past_key_value=past_key_values,",
                            "            cache=past_key_values,")
        text = text.replace(
            "past_key_values.self_attention_cache.get_usable_length(inputs_embeds.shape[1])",
            "past_key_values.self_attention_cache.get_seq_length()",
        )
        text = text.replace(
            "self.audio_past_key_values[0][0].shape[2]",
            "self.audio_past_key_values.get_seq_length()",
        )
        return text.replace("past_key_values=next_encoder_cache,", "cache=next_encoder_cache,")
    if name == "utils.py":
        # Query sequence lengths through the cache interface. Tensor layout
        # and storage of keys are implementation details in Transformers 5.
        for method, variable, indent, stop in (
            ("def get_kv_cache_length(cache)", "cache", "    ", "    if isinstance(cache, tuple):"),
            ("def get_cache_length(self)", "self.cache", "        ", "        # Tuple cache format"),
        ):
            marker = f"{indent}if isinstance({variable}, DynamicCache):\n"
            start = text.index(marker, text.index(method)) + len(marker)
            end = text.index(stop, start)
            text = text[:start] + f"{indent}    return {variable}.get_seq_length()\n" + text[end:]
    return text


def _model_class(snapshot):
    with TemporaryDirectory(prefix="minicpmo_") as folder:
        for name, expected in _FILES.items():
            source = (snapshot / name).read_bytes()
            if sha256(source).hexdigest() != expected:
                raise ValueError(f"Unexpected model source or configuration: {name}")
            if name.endswith(".py"):
                code = _adapt(name, source.decode("utf-8"))
                (Path(folder) / name).write_text(code, encoding="utf-8")
        return get_class_from_dynamic_module(
            "modeling_minicpmo.MiniCPMO", folder, local_files_only=True
        )


def load_duplex_model(snapshot):
    """Load the vision, audio and speech modules for the notebook's duplex mode."""
    if transformers.__version__ != "5.27.1":
        raise RuntimeError("Run install_minicpmo.py and restart the kernel.")
    if not torch.cuda.is_available():
        raise RuntimeError("Select a kernel with CUDA PyTorch and a compatible GPU.")
    snapshot = Path(snapshot).resolve()
    model_class = _model_class(snapshot)
    config = model_class.config_class.from_pretrained(snapshot, local_files_only=True)
    # Restore the sampling defaults inherited from the previous Transformers
    # configuration class. The original speech model reads them at construction.
    config.tts_config.top_p = 1.0
    config.tts_config.top_k = 50
    config.tts_config.repetition_penalty = 1.0
    model, report = model_class.from_pretrained(
        snapshot, config=config, local_files_only=True, attn_implementation="sdpa",
        dtype=torch.bfloat16, use_safetensors=True, output_loading_info=True,
    )
    if any(report.values()):
        raise RuntimeError(f"Unexpected MiniCPM-o checkpoint keys: {report}")

    # The resampler's spatial grid is generated at construction time. It is
    # absent from the weights and must be regenerated after meta-device loading.
    model.resampler._set_2d_pos_cache(model.resampler.max_size)
    model.eval().cuda()
    model.init_tts()
    return model
