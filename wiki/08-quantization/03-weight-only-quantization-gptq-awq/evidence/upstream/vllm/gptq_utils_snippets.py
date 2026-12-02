# Source: https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/utils/gptq_utils.py
# Commit: 16463f0f386fe6260fb6c0c037f28f687c8a122b (Apache-2.0, see LICENSE in this directory)

# --- Lines 23-84 ---
def normalize_and_validate_gptq_desc_act(
    desc_act: bool,
    group_size: int | None,
    dynamic: Mapping[str, Any],
) -> bool:
    base_desc_act = desc_act
    if desc_act and group_size == -1:
        # With one group per output channel, activation ordering is a no-op.
        desc_act = False
    if desc_act:
        raise ValueError(
            "GPTQ group activation ordering (desc_act=True) is no longer "
            "supported. Use a checkpoint with static activation ordering "
            "or desc_act=False."
        )

    for pattern, overrides in dynamic.items():
        if pattern.startswith("-:") or not isinstance(overrides, Mapping):
            continue
        dynamic_desc_act = overrides.get("desc_act", base_desc_act)
        dynamic_group_size = overrides.get("group_size", group_size)
        if dynamic_desc_act and dynamic_group_size != -1:
            raise ValueError(
                "GPTQ group activation ordering (desc_act=True) is no longer "
                f"supported, but is enabled by dynamic rule {pattern!r}. Use "
                "a checkpoint with static activation ordering or desc_act=False."
            )
    return desc_act


# Match dynamic rules with module name (prefix) and override quantize
# config if module (prefix) matches a rule
def override_config(config: AutoGPTQConfig, prefix: str):
    weight_bits = get_dynamic_override(config, prefix, "bits", config.weight_bits)
    if isinstance(weight_bits, int):
        config.weight_bits = weight_bits
    group_size = get_dynamic_override(config, prefix, "group_size", config.group_size)
    if isinstance(group_size, int):
        config.group_size = group_size
    desc_act = get_dynamic_override(config, prefix, "desc_act", config.desc_act)
    if isinstance(desc_act, bool):
        config.desc_act = desc_act

    if config.desc_act and config.group_size == -1:
        # Activation ordering is a no-op for channelwise quantization.
        config.desc_act = False

    config.pack_factor = 32 // config.weight_bits  # packed into int32
    assert isinstance(config, AutoGPTQConfig)
    is_sym = get_dynamic_override(config, prefix, "sym", config.is_sym)
    if isinstance(is_sym, bool):
        config.is_sym = is_sym

    if (config.weight_bits, config.is_sym) not in config.TYPE_MAP:
        raise ValueError(
            "Unsupported quantization config: "
            f"bits={config.weight_bits}, sym={config.is_sym}"
        )

    config.quant_type = config.TYPE_MAP[(config.weight_bits, config.is_sym)]


