import unittest

from vram_calc import (
    compare_precisions,
    estimate_lora_vram,
    estimate_vram,
    filter_models_by_vram,
    load_models,
    max_concurrency_for_vram,
    max_context_for_vram,
    per_token_kv_bytes,
)


class TestVramCalc(unittest.TestCase):
    def setUp(self) -> None:
        self.models = {m["slug"]: m for m in load_models()}

    def test_qwen3_32b_int4_32k(self) -> None:
        est = estimate_vram(self.models["qwen3-32b"], bits_per_param=4.0, context_length=32768, concurrency=1)
        self.assertAlmostEqual(est.weights_gb, 16.4, places=2)
        self.assertAlmostEqual(est.overhead_gb, 1.82, places=2)
        self.assertGreater(est.kv_cache_gb, 7.0)
        self.assertTrue(any(f["gpu"] == "RTX 5090" for f in est.fits))

    def test_fp8_kv_halves_kv_cache(self) -> None:
        m = self.models["llama-3-3-70b"]
        fp16 = per_token_kv_bytes(m, fp8_kv=False)
        fp8 = per_token_kv_bytes(m, fp8_kv=True)
        self.assertEqual(fp16, fp8 * 2)

    def test_mla_deepseek_r1_fits_8x_h100_at_int4(self) -> None:
        est = estimate_vram(self.models["deepseek-r1"], bits_per_param=4.0, context_length=32768, concurrency=1)
        self.assertAlmostEqual(est.weights_gb, 335.5, places=2)
        self.assertTrue(any(f["gpu"] == "8x H100" for f in est.fits))

    def test_all_catalog_models_estimate_cleanly(self) -> None:
        models = load_models()
        self.assertEqual(len(models), len(self.models))
        self.assertGreaterEqual(len(models), 100)
        for m in models:
            est = estimate_vram(m, bits_per_param=4.0, context_length=8192, concurrency=1)
            self.assertGreater(est.weights_gb, 0)
            self.assertGreater(est.kv_cache_gb, 0)
            self.assertGreater(est.total_gb, est.weights_gb)

    def test_filter_models_by_vram_24gb(self) -> None:
        models = load_models()
        fitting = filter_models_by_vram(models, max_vram_gb=24.0, bits_per_param=4.0, context_length=8192)
        self.assertGreater(len(fitting), 0)
        self.assertTrue(all(e.total_gb <= 24.0 for e in fitting))
        self.assertEqual([e.total_gb for e in fitting], sorted([e.total_gb for e in fitting], reverse=True))
        self.assertIn("qwen3-32b", {e.slug for e in fitting})
        self.assertNotIn("deepseek-r1", {e.slug for e in fitting})

    def test_compare_precisions_monotonic(self) -> None:
        rows = compare_precisions(self.models["qwen3-32b"], context_length=8192, concurrency=1)
        self.assertEqual([r["bits_per_param"] for r in rows], [16.0, 8.0, 4.0])
        self.assertGreater(rows[0]["total_gb"], rows[1]["total_gb"])
        self.assertGreater(rows[1]["total_gb"], rows[2]["total_gb"])
        self.assertTrue(all(r["recommended_gpu"] for r in rows))

    def test_max_context_for_vram_fp8_doubles_context(self) -> None:
        m = self.models["qwen3-32b"]
        fp16 = max_context_for_vram(m, max_vram_gb=24.0, bits_per_param=4.0, concurrency=1, fp8_kv=False)
        fp8 = max_context_for_vram(m, max_vram_gb=24.0, bits_per_param=4.0, concurrency=1, fp8_kv=True)
        self.assertGreater(fp16["max_context_tokens"], 20000)
        self.assertAlmostEqual(fp8["max_context_tokens"] / fp16["max_context_tokens"], 2.0, places=2)
        too_small = max_context_for_vram(m, max_vram_gb=8.0, bits_per_param=4.0)
        self.assertEqual(too_small["max_context_tokens"], 0)

    def test_estimate_lora_vram_qlora_vs_lora(self) -> None:
        m = self.models["qwen3-32b"]
        qlora = estimate_lora_vram(m, bits_per_param=4.0, seq_length=2048, batch_size=1, lora_rank=16, optimizer_bits=8, grad_checkpointing=True)
        lora16 = estimate_lora_vram(m, bits_per_param=16.0, seq_length=2048, batch_size=1, lora_rank=16, optimizer_bits=8, grad_checkpointing=True)
        no_ckpt = estimate_lora_vram(m, bits_per_param=4.0, seq_length=2048, batch_size=1, lora_rank=16, optimizer_bits=8, grad_checkpointing=False)
        self.assertEqual(qlora["mode"], "QLoRA")
        self.assertEqual(lora16["mode"], "LoRA")
        self.assertLess(qlora["total_gb"], lora16["total_gb"])
        self.assertLess(qlora["activations_gb"], no_ckpt["activations_gb"])
        self.assertTrue(any(f["gpu"] == "RTX 4090" for f in qlora["fits"]))

    def test_max_concurrency_for_vram_fp8_doubles_concurrency(self) -> None:
        m = self.models["qwen3-32b"]
        fp16 = max_concurrency_for_vram(m, max_vram_gb=80.0, bits_per_param=4.0, context_length=8192, fp8_kv=False)
        fp8 = max_concurrency_for_vram(m, max_vram_gb=80.0, bits_per_param=4.0, context_length=8192, fp8_kv=True)
        self.assertGreater(fp16["max_concurrency"], 20)
        self.assertGreaterEqual(fp8["max_concurrency"], fp16["max_concurrency"] * 2)
        too_small = max_concurrency_for_vram(m, max_vram_gb=8.0, bits_per_param=4.0, context_length=8192)
        self.assertEqual(too_small["max_concurrency"], 0)


if __name__ == "__main__":
    unittest.main()
