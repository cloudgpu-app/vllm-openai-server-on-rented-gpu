"""Sanity checks for vram_estimate.py (no GPU, no network)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import vram_estimate as v  # noqa: E402


def test_kv_per_token_qwen7b():
    # 2 (K,V) * 28 layers * 4 kv heads * 128 dim * 2 bytes = 57344 B = 56 KiB
    r = v.estimate(*v.PRESETS["qwen2.5-7b"], vram_gb=24, context=8192)
    assert r["kv_cache_kib_per_token"] == 56.0
    assert 14.0 < r["weights_gb_per_gpu"] < 14.5
    assert r["fits"]


def test_72b_bf16_does_not_fit_one_80g():
    r = v.estimate(*v.PRESETS["qwen2.5-72b"], vram_gb=80, context=8192)
    assert not r["fits"]


def test_tensor_parallel_splits_weights_and_kv():
    one = v.estimate(*v.PRESETS["qwen2.5-32b"], vram_gb=80, context=8192, tp=1)
    two = v.estimate(*v.PRESETS["qwen2.5-32b"], vram_gb=80, context=8192, tp=2)
    assert abs(two["weights_gb_per_gpu"] * 2 - one["weights_gb_per_gpu"]) < 0.02
    assert two["kv_cache_tokens"] > one["kv_cache_tokens"] * 2


def test_fp8_kv_doubles_capacity():
    a = v.estimate(*v.PRESETS["llama3.1-8b"], vram_gb=24, context=8192)
    b = v.estimate(*v.PRESETS["llama3.1-8b"], vram_gb=24, context=8192, kv_dtype="fp8")
    assert 1.9 < b["kv_cache_tokens"] / a["kv_cache_tokens"] < 2.1


def test_cli_exit_codes():
    assert v.main(["--preset", "qwen2.5-7b", "--vram", "24"]) == 0
    assert v.main(["--preset", "qwen2.5-72b", "--vram", "24"]) == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
