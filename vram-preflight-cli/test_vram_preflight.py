import io
import json
import unittest
from contextlib import redirect_stdout

import vram_preflight as vp


class TestVramPreflight(unittest.TestCase):
    def test_qwen3_32b_q4_fits_32gb(self):
        res = vp.estimate_vram("qwen3-32b", bits=4.5, context_len=16384, concurrency=1, kv_dtype="fp8")
        self.assertLess(res["total_estimated_gb"], 24.0)
        self.assertTrue(any(g["vram_gb"] == 32.0 for g in res["fitting_gpus"]))
        self.assertIn("/vram/qwen3-32b", res["calculator_url"])

    def test_fp8_kv_halves_fp16_kv(self):
        r16 = vp.estimate_vram("llama-3-3-70b", bits=4.5, context_len=16384, concurrency=2, kv_dtype="fp16")
        r8 = vp.estimate_vram("llama-3-3-70b", bits=4.5, context_len=16384, concurrency=2, kv_dtype="fp8")
        self.assertAlmostEqual(r8["kv_cache_gb"] * 2.0, r16["kv_cache_gb"], places=1)

    def test_moe_counts_all_experts(self):
        res = vp.estimate_vram("deepseek-r1", bits=4.5, context_len=32768, concurrency=2, kv_dtype="fp8")
        self.assertTrue(res["is_moe"])
        self.assertGreater(res["weights_gb"], 350.0)
        self.assertIn("/vram/deepseek-r1", res["calculator_url"])

    def test_qlora_adds_training_overhead(self):
        inf = vp.estimate_vram("llama-3-1-8b", bits=4.5, context_len=4096, concurrency=1, workload="inference")
        ql = vp.estimate_vram("llama-3-1-8b", bits=4.5, context_len=4096, concurrency=1, workload="qlora")
        self.assertGreater(ql["total_estimated_gb"], inf["total_estimated_gb"])

    def test_full_finetune_uses_bf16_plus_optimizer(self):
        ft = vp.estimate_vram("llama-3-1-8b", workload="full_ft", context_len=4096, concurrency=1)
        self.assertGreater(ft["total_estimated_gb"], 120.0)
        self.assertEqual(ft["bits_per_param"], 16.0)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            vp.estimate_vram("unknown-model")
        with self.assertRaises(ValueError):
            vp.estimate_vram("qwen3-32b", bits=0)
        with self.assertRaises(ValueError):
            vp.estimate_vram("qwen3-32b", kv_dtype="int2")

    def test_cli_json_output(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = vp.main(["--model", "llama-3-3-70b", "--bits", "8", "--context", "16384", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["model_slug"], "llama-3-3-70b")
        self.assertGreater(data["weights_gb"], 65.0)

    def test_cli_text_output(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = vp.main(["--model", "qwen3-32b", "--bits", "4.5"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("Qwen3-32B", out)
        self.assertIn("https://cloudgpu.app/vram/qwen3-32b", out)


if __name__ == "__main__":
    unittest.main()
