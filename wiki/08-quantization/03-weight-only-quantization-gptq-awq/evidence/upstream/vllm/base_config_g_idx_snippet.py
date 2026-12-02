# Source: https://github.com/vllm-project/vllm/blob/16463f0f386fe6260fb6c0c037f28f687c8a122b/vllm/model_executor/layers/quantization/base_config.py
# Commit: 16463f0f386fe6260fb6c0c037f28f687c8a122b (Apache-2.0, see LICENSE in this directory)

# --- Lines 266-273 ---
    @staticmethod
    def get_checkpoint_weight_mapper() -> "WeightsMapper":
        """Discard activation-order metadata unused by supported kernels."""
        from vllm.model_executor.models.utils import WeightsMapper

        return WeightsMapper(orig_to_new_suffix={".g_idx": None})

    def get_kv_cache_dtype(self, prefix: str) -> "CacheDType | None":
