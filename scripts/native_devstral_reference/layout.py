"""Exact selected definitions from customer source; no runner/capture imports."""
from dataclasses import dataclass
from numbers import Integral

def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)

@dataclass(frozen=True)
class AttentionLayout:
    model: object
    text_model: object
    config: object
    blocks: tuple
    attention_modules: tuple
    o_proj: tuple
    query_heads: tuple
    kv_heads: tuple
    head_dims: tuple

def resolve_layout(model, *, tp_size=1):
    """Resolve only mistral3 and qwen3_moe, verifying unsharded projections.

    GPT attention is deliberately unsupported: its native sink and window
    semantics require a separate adapter. Head dimensions may differ from
    hidden_size / num_attention_heads when explicitly specified by config.
    """
    if _positive(tp_size, "tp_size") != 1:
        raise NotImplementedError("HF capture binding supports TP=1 only")
    cfg = model.config
    kind = getattr(cfg, "model_type", None)
    if kind == "mistral3":
        text_model, cfg = model.model.language_model, cfg.text_config
    elif kind == "qwen3_moe":
        text_model = model.model
    elif isinstance(kind, str) and kind.startswith("gpt"):
        raise NotImplementedError("GPT requires native sinks/windows support; unsupported")
    else:
        raise NotImplementedError(f"unsupported model_type: {kind!r}")
    if getattr(text_model, "config", cfg) is not cfg:
        raise ValueError("text submodel must share the resolved text config")
    for owner in (model, text_model, cfg):
        for field in ("_tp_size", "tp_size", "pretraining_tp"):
            value = getattr(owner, field, None)
            if value is not None and _positive(value, field) != 1:
                raise NotImplementedError("HF capture binding supports TP=1 only")
    blocks = tuple(text_model.layers)
    count = _positive(cfg.num_hidden_layers, "num_hidden_layers")
    if len(blocks) != count or len({id(b) for b in blocks}) != count:
        raise ValueError("decoder blocks do not match num_hidden_layers")
    hidden = _positive(cfg.hidden_size, "hidden_size")
    heads = _positive(cfg.num_attention_heads, "num_attention_heads")
    kv = _positive(cfg.num_key_value_heads, "num_key_value_heads")
    if heads % kv:
        raise ValueError("query heads must be divisible by KV heads")
    dim = getattr(cfg, "head_dim", None)
    if dim is None:
        if hidden % heads:
            raise ValueError("hidden_size must divide into heads without explicit head_dim")
        dim = hidden // heads
    dim = _positive(dim, "head_dim")
    modules, projections = [], []
    for index, block in enumerate(blocks):
        attn = block.self_attn
        if getattr(attn, "layer_idx", None) != index:
            raise ValueError(f"attention layer_idx mismatch at layer {index}")
        for field, expected in (("head_dim", dim), ("num_heads", heads),
                                ("num_attention_heads", heads),
                                ("num_key_value_heads", kv),
                                ("num_key_value_groups", heads // kv)):
            actual = getattr(attn, field, expected)
            if actual != expected:
                raise ValueError(f"{field} disagrees with config at layer {index}")
        for field, shape in (("q_proj", (heads * dim, hidden)),
                             ("k_proj", (kv * dim, hidden)),
                             ("v_proj", (kv * dim, hidden)),
                             ("o_proj", (hidden, heads * dim))):
            projection = getattr(attn, field)
            if tuple(projection.weight.shape) != shape:
                raise ValueError(f"{field} shape disagrees with config at layer {index}; TP=1 required")
        modules.append(attn)
        projections.append(attn.o_proj)
    if len({id(m) for m in modules}) != count:
        raise ValueError("attention modules must be distinct")
    return AttentionLayout(model, text_model, cfg, blocks, tuple(modules),
                           tuple(projections), (heads,) * count,
                           (kv,) * count, (dim,) * count)
