"""Load the two pinned DeepSeek-OCR snapshots with Transformers 5.27.1.

The original model code targets 4.46.3. Adapt a verified, private copy of
its Python files. Do not change installed packages, cached files or weights.
"""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import transformers
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, BitsAndBytesConfig, LlamaConfig
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.models.llama.modeling_llama import LlamaAttention, LlamaRotaryEmbedding


# Each revision has its own OCR module. The other four files are identical.
_SNAPSHOTS = {
    "deepseek-ai/DeepSeek-OCR": (
        "9f30c71f441d010e5429c532364a86705536c53a",
        "5835e0b9e1942fe36df9123009d1d80a2b78ccbe6a2d535668a6561e3d4068b1",
    ),
    "Jalea96/DeepSeek-OCR-bnb-4bit-NF4": (
        "67154c793a4f82f7e68df248df2d180c84e945e3",
        "d0a485cc15f1ffb8b0d3e57b8d264d57930a5e90657991b77da70df875bf5201",
    ),
}
_SHARED = {
    "configuration_deepseek_v2.py": "6ab21f29a4722e26fa28c8e0d4277591689a598df17cf6c712330e8f62b3fc7c",
    "conversation.py": "ec7b6ce89bcda643de1f43269ffa66a7b2e65dc3ed30e427958f776546b4ba03",
    "deepencoder.py": "0ae2fb6d1e5ae8cf100fc32f854830acd08c821a0a1f23a94a76588c222ddcf2",
    "modeling_deepseekv2.py": "69184a0493d1fdac21c360f9f9eabc5b5af3188e0265df44cfaeafc44f9095e3",
}


class OCRAttention(LlamaAttention):
    """Give the OCR decoder the three outputs it expects from attention."""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.rope_config = LlamaConfig(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            max_position_embeddings=config.max_position_embeddings,
            rope_parameters={"rope_type": "default", "rope_theta": config.rope_theta},
        )
        self.rotary_emb = None

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_value=None, output_attentions=False, use_cache=False, **kwargs):
        # Build the frequencies on a real device after loading the weights.
        # The checkpoint has no values for a rotary buffer built on "meta".
        if self.rotary_emb is None or self.rotary_emb.inv_freq.device != hidden_states.device:
            self.rotary_emb = LlamaRotaryEmbedding(self.rope_config).to(hidden_states.device)
        output, weights = super().forward(
            hidden_states,
            position_embeddings=self.rotary_emb(hidden_states, position_ids),
            attention_mask=attention_mask,
            cache=past_key_value,
            **kwargs,
        )
        # Transformers updates the cache in place.
        return output, weights, past_key_value


def _replace_block(text, start, stop, replacement):
    first = text.index(start)
    return text[:first] + replacement + text[text.index(stop, first):]


def _adapt(name, text):
    if name == "configuration_deepseek_v2.py":
        # Preserve the two explicit model settings through config initialization.
        return text.replace(
            "        self.use_mla = use_mla",
            "        self.use_mla = use_mla\n"
            "        self.pad_token_id = pad_token_id\n"
            "        self.tie_word_embeddings = tie_word_embeddings",
        )
    if name == "deepencoder.py":
        # Construct image position IDs on the embedding device at inference.
        text = _replace_block(text, "        self.register_buffer(", "    def forward(", "\n")
        return text.replace(
            "self.position_embedding(self.position_ids)",
            "self.position_embedding(torch.arange(self.num_positions, device=embeddings.device)[None])",
        )
    if name == "modeling_deepseekv2.py":
        # The current LlamaAttention handles both eager and FlashAttention.
        text = _replace_block(
            text, "from transformers.models.llama.", "from transformers.modeling_outputs",
            "from deepseek_ocr_compat import OCRAttention\n"
            "from transformers.generation import GenerationMixin\n",
        )
        text = text.replace('"mha_eager": LlamaAttention', '"mha_eager": OCRAttention')
        text = text.replace('"mha_flash_attention_2": LlamaFlashAttention2',
                            '"mha_flash_attention_2": OCRAttention')
        text = text.replace("_supports_flash_attn_2 = True", "_supports_flash_attn = True")
        # Retire the old PyTorch 1.x tracing hooks and legacy tuple cache.
        text = text.replace("    is_torch_greater_or_equal_than_1_13,\n", "")
        text = text.replace("from transformers.utils.import_utils import is_torch_fx_available", "")
        text = _replace_block(text, "# This makes", "logger = logging.get_logger", "")
        text = _replace_block(
            text, "            use_legacy_cache =", "        if position_ids is None:",
            "            if past_key_values is None:\n"
            "                past_key_values = DynamicCache()\n"
            "            past_key_values_length = past_key_values.get_seq_length()\n\n",
        )
        text = _replace_block(text, "            next_cache = (", "        if not return_dict:",
                              "            next_cache = next_decoder_cache\n")
        text = text.replace("class DeepseekV2ForCausalLM(DeepseekV2PreTrainedModel):",
                            "class DeepseekV2ForCausalLM(DeepseekV2PreTrainedModel, GenerationMixin):")
        text = text.replace('_tied_weights_keys = ["lm_head.weight"]',
                            '_tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}')
        return text.replace("past_key_values", "cache")
    if name == "modeling_deepseekocr.py":
        text = text.replace(
            '    model_type = "DeepseekOCR"',
            '    model_type = "DeepseekOCR"\n'
            '    def __init__(self, **kwargs):\n'
            '        super().__init__(**kwargs)',
        )
        # Delegate generation to the new cache API. Drop the old initializer
        # override so OCR cannot disable parameter resets for the whole kernel.
        text = _replace_block(
            text, "    def prepare_inputs_for_generation(", "    def infer(",
            "    prepare_inputs_for_generation = GenerationMixin.prepare_inputs_for_generation\n\n",
        )
        text = text.replace("        self.disable_torch_init()", "")
        text = text.replace("past_key_values", "cache")
        # Only parse literal coordinates and drawing data from model output.
        return ("from ast import literal_eval\nfrom transformers.generation import GenerationMixin\n"
                + text.replace("eval(", "literal_eval("))
    return text


def _verified_class(snapshot, hashes):
    with TemporaryDirectory(prefix="ocr_") as directory:
        for name, expected in hashes.items():
            source = (snapshot / name).read_bytes()
            if sha256(source).hexdigest() != expected:
                raise ValueError(f"Unexpected DeepSeek-OCR source file: {name}")
            adapted = _adapt(name, source.decode("utf-8"))
            (Path(directory) / name).write_text(adapted, encoding="utf-8")
        return get_class_from_dynamic_module(
            "modeling_deepseekocr.DeepseekOCRForCausalLM", directory, local_files_only=True
        )


def load_ocr(model_name, revision, attention_backend="eager"):
    """Return the tokenizer and inference model for one supported snapshot."""
    if transformers.__version__ != "5.27.1":
        raise RuntimeError("Install requirements-transformers.txt and restart the notebook kernel.")
    if model_name not in _SNAPSHOTS or revision != _SNAPSHOTS[model_name][0]:
        raise ValueError("Use one of the two reviewed model revisions from the notebooks.")
    if attention_backend not in ("eager", "flash_attention_2"):
        raise ValueError("Unsupported attention backend.")
    hashes = {**_SHARED, "modeling_deepseekocr.py": _SNAPSHOTS[model_name][1]}
    snapshot = Path(snapshot_download(
        repo_id=model_name, revision=revision, allow_patterns=[*hashes, "*.json", "*.safetensors"]
    ))
    model_class = _verified_class(snapshot, hashes)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    config = model_class.config_class.from_pretrained(snapshot, local_files_only=True)
    if model_name == "Jalea96/DeepSeek-OCR-bnb-4bit-NF4":
        options = dict(quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        ))
    else:
        options = dict(dtype=torch.bfloat16)
    model = model_class.from_pretrained(
        snapshot, config=config, local_files_only=True, use_safetensors=True,
        attn_implementation=attention_backend, device_map="cuda:0", **options,
    ).eval()
    return tokenizer, model
