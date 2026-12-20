import unittest

import torch

from benchmark_backbones import load_native, native_descriptor, split_backbone


class SplitTests(unittest.TestCase):
    def test_pretrained_splits_match_native_prelogits(self):
        torch.set_num_threads(4)
        torch.manual_seed(5)
        x = torch.randn(2, 3, 224, 224)
        for name in ("resnet18", "deit_tiny_patch16_224", "fastvit_t8"):
            with self.subTest(model=name), torch.no_grad():
                native = load_native(name)
                prefix, tail, dim = split_backbone(name)
                expected = native_descriptor(native, name, x)
                actual = tail(prefix(x))
                self.assertEqual(tuple(actual.shape), (2, dim))
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
                self.assertTrue(all(not p.requires_grad for p in prefix.parameters()))


if __name__ == "__main__":
    unittest.main()
