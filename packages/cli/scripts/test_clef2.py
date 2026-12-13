"""Run with python -m unittest discover -s packages/cli/scripts."""
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import clef2 as c


class Clef2Test(unittest.TestCase):
    def test_expert_schedule(self):
        for recipe, gate, down in [
            ("UD-Q4_K_XL", [c.Q4K]*24 + [c.Q5K]*16, [c.Q5K]*16 + [c.Q6K]*24),
            ("UD-Q6_K", [c.Q5K]*16 + [c.Q6K]*24, [c.Q6K]*40),
        ]:
            for op, expected in [("gate", gate), ("up", gate), ("down", down)]:
                names = [f"blk.{i}.ffn_{op}_exps.weight" for i in range(40)]
                self.assertEqual([c.quant_type(recipe, name) for name in names], expected)

    def test_tables_and_layout(self):
        for recipe, types in [
            ("UD-Q4_K_XL", [c.IQ4NL, c.IQ4NL, c.Q6K]),
            ("UD-Q6_K", [c.Q6K, c.Q8, c.Q8]),
        ]:
            x = np.zeros((2, 256), dtype=np.uint16)
            parts = [("token_embd.weight", x), ("per_layer_token_embd.weight", (x, x)), ("output.weight", x)]
            layout = c.layout_of(parts, recipe)
            self.assertEqual([kind for _, kind, _ in layout.values()], types)
            self.assertEqual(layout[parts[1][0]][0], (4, 256))
            self.assertTrue(all(offset % 32 == 0 for _, _, offset in layout.values()))
            header = c.header({"general.architecture": "qwen4exp"}, layout)
            self.assertEqual(struct.unpack_from("<4sIQQ", header), (b"GGUF", 3, 3, 1))
            self.assertEqual(len(header) % 32, 0)
            with self.assertRaises(ValueError):
                c.layout_of([("output.weight", x[:, :-1])], recipe)

    def test_incomplete_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = "model-1.safetensors"
            index = {"weight_map": {"x": file}}
            (root/"model.safetensors.index.json").write_text(json.dumps(index))
            header = json.dumps({"x": {"shape": [2], "dtype": "BF16", "data_offsets": [0, 4]}}).encode()
            data = struct.pack("<Q", len(header)) + header
            (root/file).write_bytes(data)
            with self.assertRaisesRegex(ValueError, "incomplete tensor"):
                c.checkpoint(root)
            (root/file).write_bytes(data + bytes.fromhex("803f00c0"))
            np.testing.assert_equal(c.fp32(c.checkpoint(root)["x"]), [1, -2])

    @unittest.skipUnless(os.environ.get("GGML_BASE_LIBRARY"), "requires libggml-base")
    def test_packed_bytes_for_every_format(self):
        encode = c.quantizer()
        x = np.arange(512, dtype=np.float32).reshape(2, 256) / 32
        for kind, (block, size) in c.BLOCKS.items():
            packed = encode((x, kind, None))
            self.assertEqual(packed.nbytes, 512 // block * size)
            self.assertTrue(packed.any())
            for row, part in zip(x, packed.reshape(2, -1)):
                np.testing.assert_equal(encode((row, kind, None)), part)


if __name__ == "__main__":
    unittest.main()
