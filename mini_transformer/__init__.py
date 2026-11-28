"""
Mini-Transformer package - Pure NumPy implementation from scratch.
Version: 1.0.4
"""

from mini_transformer.tokenizer import CharacterTokenizer, BPETokenizer
from mini_transformer.layers import (
    Module,
    Linear,
    Embedding,
    PositionalEmbedding,
    LayerNorm,
    RMSNorm,
    ReLU,
    GELU,
    FeedForward,
    Dropout,
)
from mini_transformer.attention import CausalSelfAttention, KVCache, RingBufferKVCache
from mini_transformer.block import TransformerBlock
from mini_transformer.model import MiniTransformer
from mini_transformer.loss import CrossEntropyLoss
from mini_transformer.optimizer import (
    Adam,
    SGD,
    LRScheduler,
    CosineAnnealingLR,
    CosineAnnealingWarmupLR,
    StepLR,
)
from mini_transformer.sampler import generate, sample_next_token
from mini_transformer.quantization import quantize_weights, dequantize_weights
from mini_transformer.lora import (
    LoRALinear,
    apply_lora,
    get_lora_params_and_grads,
    save_adapter,
    load_adapter,
    merge_lora_weights,
    unmerge_lora_weights,
)
from mini_transformer.simpo import (
    SimPOLoss,
    create_preference_dataset,
    train_simpo,
)
from mini_transformer.server import (
    ChatCompletionServer,
    start_server,
    create_server,
    BatchScheduler,
    MultiWorkerBatchScheduler,
)
from mini_transformer.safetensors import (
    load_safetensors,
    save_safetensors,
    convert_safetensors_to_npz,
)
from mini_transformer.speculative import (
    SpeculativeDecoder,
    SpeculativeStats,
)
from mini_transformer.paged_attention import (
    PagedKVCache,
    BlockManager,
)
from mini_transformer.dora import (
    DoRALinear,
    apply_dora,
    get_dora_params_and_grads,
    merge_dora_weights,
    unmerge_dora_weights,
    save_dora_adapter,
    load_dora_adapter,
)
from mini_transformer.orpo import (
    ORPOLoss,
    train_orpo,
)
from mini_transformer.smoothquant import (
    SmoothQuantLinear,
    compute_smoothquant_factors,
    quantize_fp8,
    generate_fp8_tables,
)
from mini_transformer.bitnet import (
    BitLinear,
    quantize_weights_ternary,
    pack_ternary_matrix,
    unpack_ternary_matrix,
    quantize_activations_int8,
    addition_only_gemm,
    quantize_model_bitnet,
)
from mini_transformer.medusa import (
    MedusaHead,
    MedusaModel,
    MedusaStats,
    MedusaDecoder,
    generate_medusa,
    build_tree_attention_mask,
    generate_tree_candidates,
    verify_tree_candidates,
)
from mini_transformer.continuous_batching import (
    SequenceGroup,
    SequenceStatus,
    DynamicPreemptionManager,
    ContinuousBatchScheduler,
)
from mini_transformer.moe import (
    MoEConfig,
    MoEGate,
    SparseMoE,
)
from mini_transformer.mamba import (
    MambaConfig,
    CausalConv1D,
    SelectiveSSM,
    MambaBlock,
    HybridMambaTransformer,
)
from mini_transformer.codegen import (
    CCodeGenerator,
    SIMDKernelManager,
    fast_bitnet_gemm,
    fast_paged_gather,
    get_simd_status,
)
from mini_transformer.mla import (
    MLAConfig,
    LatentKVCache,
    MultiHeadLatentAttention,
)
from mini_transformer.flash_attention import (
    FlashAttention2Config,
    FlashAttention2,
    flash_attention_2_forward,
    flash_attention_2_backward,
)
from mini_transformer.reasoning import (
    ThinkingBudgetConfig,
    ProcessRewardModel,
    TreeOfThoughtsSearch,
    BestOfNReasoning,
    CoTReasoningEngine,
)
from mini_transformer.grpo import (
    GRPOConfig,
    compute_group_advantages,
    compute_grpo_loss,
    FormatRewardVerifier,
    AccuracyRewardVerifier,
    CompositeRewardVerifier,
    GRPOTrainer,
)
from mini_transformer.agent import (
    Tool,
    ToolRegistry,
    make_calculator_tool,
    make_memory_store_tool,
    make_lookup_tool,
    AgentStep,
    AgentResult,
    ReActAgent,
)
from mini_transformer.yarn import (
    YaRNConfig,
    compute_yarn_frequencies,
    precompute_yarn_freqs,
    compute_dynamic_ntk_base,
)

__version__ = "1.2.2"

__all__ = [
    "__version__",
    "CharacterTokenizer",
    "BPETokenizer",
    "Module",
    "Linear",
    "Embedding",
    "PositionalEmbedding",
    "LayerNorm",
    "RMSNorm",
    "ReLU",
    "GELU",
    "FeedForward",
    "Dropout",
    "CausalSelfAttention",
    "KVCache",
    "RingBufferKVCache",
    "TransformerBlock",
    "MiniTransformer",
    "CrossEntropyLoss",
    "Adam",
    "SGD",
    "LRScheduler",
    "CosineAnnealingLR",
    "CosineAnnealingWarmupLR",
    "StepLR",
    "generate",
    "sample_next_token",
    "quantize_weights",
    "dequantize_weights",
    "LoRALinear",
    "apply_lora",
    "get_lora_params_and_grads",
    "save_adapter",
    "load_adapter",
    "merge_lora_weights",
    "unmerge_lora_weights",
    "SimPOLoss",
    "create_preference_dataset",
    "train_simpo",
    "ChatCompletionServer",
    "start_server",
    "create_server",
    "BatchScheduler",
    "MultiWorkerBatchScheduler",
    "load_safetensors",
    "save_safetensors",
    "convert_safetensors_to_npz",
    "SpeculativeDecoder",
    "SpeculativeStats",
    "PagedKVCache",
    "BlockManager",
    "DoRALinear",
    "apply_dora",
    "get_dora_params_and_grads",
    "merge_dora_weights",
    "unmerge_dora_weights",
    "save_dora_adapter",
    "load_dora_adapter",
    "ORPOLoss",
    "train_orpo",
    "SmoothQuantLinear",
    "compute_smoothquant_factors",
    "quantize_fp8",
    "generate_fp8_tables",
    "BitLinear",
    "quantize_weights_ternary",
    "pack_ternary_matrix",
    "unpack_ternary_matrix",
    "quantize_activations_int8",
    "addition_only_gemm",
    "quantize_model_bitnet",
    "MedusaHead",
    "MedusaModel",
    "MedusaStats",
    "MedusaDecoder",
    "generate_medusa",
    "build_tree_attention_mask",
    "generate_tree_candidates",
    "verify_tree_candidates",
    "SequenceGroup",
    "SequenceStatus",
    "DynamicPreemptionManager",
    "ContinuousBatchScheduler",
    "MoEConfig",
    "MoEGate",
    "SparseMoE",
    "MambaConfig",
    "CausalConv1D",
    "SelectiveSSM",
    "MambaBlock",
    "HybridMambaTransformer",
    "CCodeGenerator",
    "SIMDKernelManager",
    "fast_bitnet_gemm",
    "fast_paged_gather",
    "get_simd_status",
    "MLAConfig",
    "LatentKVCache",
    "MultiHeadLatentAttention",
    "FlashAttention2Config",
    "FlashAttention2",
    "flash_attention_2_forward",
    "flash_attention_2_backward",
    "ThinkingBudgetConfig",
    "ProcessRewardModel",
    "TreeOfThoughtsSearch",
    "BestOfNReasoning",
    "CoTReasoningEngine",
    "GRPOConfig",
    "compute_group_advantages",
    "compute_grpo_loss",
    "FormatRewardVerifier",
    "AccuracyRewardVerifier",
    "CompositeRewardVerifier",
    "GRPOTrainer",
    "Tool",
    "ToolRegistry",
    "make_calculator_tool",
    "make_memory_store_tool",
    "make_lookup_tool",
    "AgentStep",
    "AgentResult",
    "ReActAgent",
    "YaRNConfig",
    "compute_yarn_frequencies",
    "precompute_yarn_freqs",
    "compute_dynamic_ntk_base",
]
