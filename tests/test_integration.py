"""The plugin's vLLM integration points, against the installed (stock) vLLM. Run inside the image with the plugin
pip-installed (entry points), one GPU visible. Fails loudly when a vLLM pin bump moves something we rely on."""
import os
import sys

import torch

ok = True


def check(what, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"  {'ok  ' if cond else 'FAIL'} {what}{(' -- ' + str(detail)) if detail and not cond else ''}")


# --- entry points + platform ------------------------------------------------------------------------------
from importlib.metadata import entry_points
eps = {g: {e.name: e.value for e in entry_points(group=g)} for g in ("vllm.general_plugins", "vllm.platform_plugins")}
check("general_plugins entry point", eps["vllm.general_plugins"].get("r9700") == "r9700_vllm:register", eps)
check("platform_plugins entry point", eps["vllm.platform_plugins"].get("r9700") == "r9700_vllm.platform:detect", eps)

from vllm.platforms import current_platform
from r9700_vllm.platform import R9700Platform
check("current_platform is R9700Platform", isinstance(current_platform, R9700Platform), type(current_platform))
check("is_rocm() still true", current_platform.is_rocm())
check("communicator -> R9kCommunicator",
      current_platform.get_device_communicator_cls() == "r9700_vllm.comm.r4d_ar.R9kCommunicator")
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
comm = resolve_obj_by_qualname(current_platform.get_device_communicator_cls())
check("R9kCommunicator subclasses stock CudaCommunicator", issubclass(comm, CudaCommunicator))

# --- general plugin -----------------------------------------------------------------------------------------
from vllm.plugins import load_general_plugins
load_general_plugins()

from vllm.model_executor.layers.quantization import get_quantization_config
from r9700_vllm.quant.ct import R9kCompressedTensorsConfig, R9kMxfp4MoEMethod
check("'compressed-tensors' -> R9kCompressedTensorsConfig",
      get_quantization_config("compressed-tensors") is R9kCompressedTensorsConfig)

from vllm import ModelRegistry
from r9700_vllm.models import qwen4_exp as Q
for arch, qual in Q.ARCHS.items():
    cls = ModelRegistry._try_load_model_cls(arch)
    want = getattr(Q, qual.split(":")[1])
    check(f"registry {arch} -> {want.__name__}", cls is want, cls)

# --- quant config fix-ups -------------------------------------------------------------------------------------
cfg = {
    "quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized",
    "config_groups": {
        "g_mxfp4": {"targets": ["re:.*experts.*"], "weights": {"num_bits": 4, "type": "float", "group_size": 32,
                                                              "strategy": "group", "symmetric": True,
                                                              "scale_dtype": "torch.uint8"}},
        "g_fp8": {"targets": ["re:.*self_attn.*"], "weights": {"num_bits": 8, "type": "float", "strategy": "block",
                                                              "block_structure": [128, 128], "symmetric": True}},
        "g_mtp": {"targets": ["re:mtp.*mlp.*"], "weights": {"num_bits": 8, "type": "float", "strategy": "block",
                                                            "block_structure": [128, 128], "symmetric": True}},
    },
    "ignore": ["lm_head", r"re:^mtp\."],
}
import copy
c = copy.deepcopy(cfg)
try:
    R9kCompressedTensorsConfig.from_config(c)
    check("from_config accepts a fork-style config", True)
except Exception as e:
    check("from_config accepts a fork-style config", False, e)
check("format-less fp8 group -> float-quantized", c["config_groups"]["g_fp8"].get("format") == "float-quantized")
check("MTP MLP fp8 group dropped (R9K_MTP_MLP=mxfp4)", "g_mtp" not in c["config_groups"])
import re
mtp_ign = c["ignore"][1][3:]
check("bf16 MTP: MLP un-ignored", not re.match(mtp_ign, "mtp.layers.48.mlp.experts")
      and re.match(mtp_ign, "mtp.layers.48.self_attn.qkv_proj"), c["ignore"])

# --- checkpoint stream filters ----------------------------------------------------------------------------------
gen, _ = Q.target_weights([
    ("model.language_model.layers.3.self_attn.q_scale", 0), ("model.language_model.layers.3.self_attn.attn.k_scale", 0),
    ("model.language_model.layers.3.self_attn.qkv_proj.weight_scale_inv", 1), ("lm_head.weight", 2)])
names = [n for n, _ in gen]
check("target filter", names == ["model.language_model.layers.3.self_attn.qkv_proj.weight_scale", "lm_head.weight"],
      names)
w = (torch.randn(640, 256) * 0.1).to(torch.float8_e4m3fn)
s = torch.rand(5, 2) + 0.5
mt = list(Q.mtp_weights([("mtp.lm_head.weight_q4", 0),
                         ("mtp.layers.0.mlp.experts.7.up_proj.weight", w),
                         ("mtp.layers.0.mlp.experts.7.up_proj.weight_scale_inv", s),
                         ("mtp.layers.0.self_attn.o_proj.weight_scale_inv", 3),
                         ("mtp.layers.0.self_attn.attn.k_scale", 4),
                         ("mtp.layers.0.mlp.experts.gate_up_proj", torch.randn(4, 1280, 256).to(torch.bfloat16)),
                         ("mtp.layers.0.mlp.shared_expert.up_proj.weight", torch.randn(640, 256).to(torch.bfloat16))],
                        True))
mn = {n: t for n, t in mt}
check("MTP filter: fork head dropped, fp8 + bf16 MLP -> MXFP4, scale renamed",
      set(mn) == {"mtp.layers.0.mlp.experts.7.up_proj.weight_packed", "mtp.layers.0.mlp.experts.7.up_proj.weight_scale",
                  "mtp.layers.0.self_attn.o_proj.weight_scale",
                  "mtp.layers.0.mlp.experts.gate_up_proj_packed", "mtp.layers.0.mlp.experts.gate_up_proj_scale",
                  "mtp.layers.0.mlp.shared_expert.up_proj.weight_packed",
                  "mtp.layers.0.mlp.shared_expert.up_proj.weight_scale"}, list(mn))
check("bf16 MTP MXFP4 shapes", tuple(mn["mtp.layers.0.mlp.experts.gate_up_proj_packed"].shape) == (4, 1280, 128))
p = mn.get("mtp.layers.0.mlp.experts.7.up_proj.weight_packed")
check("MTP MXFP4 shapes", p is not None and tuple(p.shape) == (640, 128)
      and tuple(mn["mtp.layers.0.mlp.experts.7.up_proj.weight_scale"].shape) == (640, 8))

# --- construction scope restores what it touches ------------------------------------------------------------
from vllm.models.qwen4_exp.amd import ple_layer
if hasattr(ple_layer, "PLEVocabParallelEmbedding"):
    stock = ple_layer.PLEVocabParallelEmbedding
    pin = torch.Tensor.pin_memory
    os.environ["R9K_PLE_FORMAT"] = "int6"
    with Q.construction_scope():
        inside = ple_layer.PLEVocabParallelEmbedding
        t = torch.empty(3, 5).pin_memory()
    check("scope installs int6 PLE subclass", inside is not stock and issubclass(inside, stock))
    check("scope pins exactly (hipHostRegister)", t.is_pinned())
    check("scope restores PLEVocabParallelEmbedding", ple_layer.PLEVocabParallelEmbedding is stock)
    check("scope restores Tensor.pin_memory", torch.Tensor.pin_memory is pin)
    os.environ["R9K_PLE_FORMAT"] = "stock"
    with Q.construction_scope():
        check("scope leaves stock PLE for non-int6 checkpoints", ple_layer.PLEVocabParallelEmbedding is stock)
else:
    # the 2026-10 nightlies renamed the PLE embedding (Qwen4ExpPLELayer); the int6 PLE scope has no target there
    check("int6 PLE scope: no PLEVocabParallelEmbedding on this nightly (section skipped)", True)

# --- MLA prefill on gfx1201: the platform answers "none valid"; the sparse layer must still fall back ---------
import inspect
from vllm.model_executor.layers.attention import mla_attention as _mla
try:
    R9700Platform.get_mla_prefill_backend_cls(None)
    _raised = False
except ValueError:
    _raised = True
check("MLA prefill: platform raises ValueError (no gfx1201 backend)", _raised)
_src = inspect.getsource(_mla)
check("MLA prefill: sparse layer falls back to the top-k MQA path on ValueError",
      "except ValueError" in _src and "top-k MQA path only" in _src)

# --- Flash-Next attributes the plugin reads (renamed in the 0.32-era nightly) ----------------------------------
try:
    from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual as _GR
    _gr_src = inspect.getsource(_GR.__init__)
    check("hyper-connection exposes its low-rank width (hc_lowrank / lora_rank)",
          "self.hc_lowrank" in _gr_src or "self.lora_rank" in _gr_src)
except ImportError as e:
    check("hyper-connection class importable", False, e)
try:
    from vllm.models.qwen4_exp.common.ple import PLEVocabParallelEmbedding as _PLE
    check("PLE embedding keeps shard_indices for the int6 loader's TP overlap",
          "shard_indices" in inspect.getsource(_PLE) or "shard_indices" in inspect.getsource(_PLE.__mro__[1]))
except ImportError as e:
    check("PLE embedding class importable", False, e)

# --- attention: our impl must keep 16-bit queries (the 2026-10 Triton impl advertises fp8 q on gfx12) -----------
from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl as _TAI
_tai_src = inspect.getsource(_TAI.__init__)
check("stock Triton impl still decides supports_quant_query_input in __init__", "supports_quant_query_input" in _tai_src)
from r9700_vllm.attn.triton3d import R9kTriton3DImpl as _R3
check("R9kTriton3DImpl pins supports_quant_query_input = False",
      "self.supports_quant_query_input = False" in inspect.getsource(_R3.__init__))

# --- draft metadata: our builder must not claim in-place updates while it maps KV blocks to kernel block 16 -----
from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadataBuilder as _TMB
from r9700_vllm.attn.triton3d import R9kTriton3DMetadataBuilder as _R3B
check("stock Triton builder still exposes supports_draft_decode_metadata_update",
      hasattr(_TMB, "supports_draft_decode_metadata_update"))
check("R9kTriton3DMetadataBuilder rebuilds draft metadata every step by default",
      "self.supports_draft_decode_metadata_update = False" in inspect.getsource(_R3B.__init__))
from vllm.v1.worker import utils as _wu
check("kernel block remap still happens at build time only (map_to_kernel_block_table)",
      "map_to_kernel_block_table" in inspect.getsource(_wu))

# --- kernels plugged into stock objects -----------------------------------------------------------------------
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_mxfp4 import (
    CompressedTensorsW4A4Mxfp4)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_mxfp4 import (  # noqa: E501
    CompressedTensorsW4A4Mxfp4MoEMethod)
from r9700_vllm.linear.mxfp4 import R9700Mxfp4LinearKernel
check("stock dense MXFP4 scheme exposes .kernel", "kernel" in CompressedTensorsW4A4Mxfp4.__init__.__code__.co_names)
check("R9kMxfp4MoEMethod subclasses stock MoE method", issubclass(R9kMxfp4MoEMethod, CompressedTensorsW4A4Mxfp4MoEMethod))
check("stock MoE pwal still builds via make_mxfp4_moe_kernel",
      "make_mxfp4_moe_kernel" in open(sys.modules[CompressedTensorsW4A4Mxfp4MoEMethod.__module__].__file__).read())

# --- methods and functions we rebind on stock objects: ours must take what stock's callers pass --------------------
# (instance rebinding via types.MethodType and module attribute swaps are invisible to subclass checks; a pin bump
# that adds or renames a parameter fails here instead of at the first forward)
import importlib


def _accepts(stock, ours):
    """Every parameter of `stock` is accepted by `ours` (by name, or via **kwargs), and `ours` requires nothing
    that `stock` does not have."""
    sp, op = inspect.signature(stock).parameters, inspect.signature(ours).parameters
    var_kw = any(p.kind is p.VAR_KEYWORD for p in op.values())
    missing = [n for n, p in sp.items() if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and n not in op
               and not var_kw]
    extra = [n for n, p in op.items() if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
             and n not in sp]
    return not missing and not extra, f"stock has {missing} we lack; we require {extra}"


_REBOUND = [
    ("vllm.models.qwen4_exp.amd.qsa", "Qwen4ExpQSAImpl.forward", "r9700_vllm.attn.qsa", "_forward"),
    ("vllm.models.qwen4_exp.amd.qsa_indexer", "QSAIndexer._select", "r9700_vllm.attn.qsa_score", "_select"),
    ("vllm.models.qwen4_exp.amd.qsa_indexer", "QSAIndexer.project_qk", "r9700_vllm.attn.indexer_glue", "_project_qk"),
    ("vllm.models.qwen4_exp.amd.qsa_indexer", "QSAIndexer.normalize_compressed_keys", "r9700_vllm.attn.indexer_glue",
     "_normalize_compressed_keys"),
    ("vllm.models.qwen4_exp.amd.hyperconnection", "GatedResidual.mix", "r9700_vllm.hc", "_mix"),
    ("vllm.models.qwen4_exp.amd.hyperconnection", "GatedResidual.combine_and_mix", "r9700_vllm.hc", "_combine_and_mix"),
    ("vllm.models.qwen4_exp.amd.model", "Qwen4ExpDecoderLayer.forward", "r9700_vllm.comm.pipe", "_forward"),
    ("vllm.model_executor.layers.fused_moe.runner.moe_runner", "MoERunner.forward", "r9700_vllm.moe.fold", "_forward"),
    ("vllm.model_executor.layers.fused_moe.runner.moe_runner", "MoERunner.forward", "r9700_vllm.moe.exl3_combine",
     "_forward"),
    ("vllm.model_executor.layers.fused_moe.modular_kernel", "FusedMoEKernelModularImpl._fused_experts",
     "r9700_vllm.moe.fold", "_fused_experts_alias"),
    ("vllm.model_executor.models.qwen3_next", "Qwen3NextMLP.forward", "r9700_vllm.moe.shared", "_forward"),
    ("vllm.model_executor.layers.linear", "ReplicatedLinear.forward", "r9700_vllm.router", "_forward"),
    ("vllm.model_executor.layers.fused_moe.router.gate_linear", "GateLinear.forward", "r9700_vllm.router", "_forward"),
    ("vllm.v1.attention.ops.rocm_aiter_mla_sparse", "rocm_sparse_attn_decode", "r9700_vllm.attn.dsv4_decode",
     "rocm_sparse_attn_decode"),
    ("vllm.v1.attention.ops.rocm_aiter_mla_sparse", "rocm_sparse_attn_decode_bf16", "r9700_vllm.attn.dsv4_decode",
     "rocm_sparse_attn_decode_bf16"),
]
for smod, sname, omod, oname in _REBOUND:
    try:
        stock = importlib.import_module(smod)
        for part in sname.split("."):
            stock = getattr(stock, part)
        ours = getattr(importlib.import_module(omod), oname)
        good, why = _accepts(stock, ours)
        check(f"rebind {sname} <- {omod.split('.', 1)[1]}.{oname}", good, why)
    except (ImportError, AttributeError) as e:
        check(f"rebind target {smod}.{sname} exists", False, e)

# --- stock APIs the GDN layer and QSA hook are written against -----------------------------------------------------
from vllm.config import CacheConfig
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.models.qwen4_exp.common.qsa_indexer import QSAIndexerMetadata
check("CacheConfig.enable_prefix_caching decides the mamba mode (no mamba_cache_mode)",
      "enable_prefix_caching" in CacheConfig.__dataclass_fields__
      and "mamba_cache_mode" not in CacheConfig.__dataclass_fields__)
check("MambaBase.get_kv_cache_config is the layer's KV hook (one-page GDN override)",
      hasattr(MambaBase, "get_kv_cache_config") and not hasattr(MambaBase, "get_kv_cache_spec"))
check("QSA indexer metadata carries seq_lens / query_start_loc (read by our QSA forward)",
      {"seq_lens", "query_start_loc"} <= set(QSAIndexerMetadata.__dataclass_fields__))
import vllm.models.qwen3_5 as q35
from r9700_vllm.models.qwen3_5 import R9kQwen3_5ForConditionalGeneration
check("27B class extends the model vLLM dispatches to on this platform (ROCm: the eager AMD model)",
      issubclass(R9kQwen3_5ForConditionalGeneration, q35.Qwen3_5ForConditionalGeneration))
from r9700_vllm.models import gdn
try:
    gdn.register_ops()      # through eager_break_during_capture, so torch must resolve the op's annotations
    check("r9700::gdn_core registers as a breakable-graph break point", hasattr(torch.ops.r9700, "gdn_core"))
except Exception as e:
    check("r9700::gdn_core registers as a breakable-graph break point", False, e)

print("ALL OK" if ok else "FAILURES")
sys.exit(0 if ok else 1)
