from __future__ import annotations
import copy
import unittest
import torch
from torch import nn
from fastvit_flower_specialized import (
    FastViTFlowerSpecialized,
    FlowerStructureAppearanceGate,
    PetalScaleCrossFusion,
)

class FastViTModuleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        self.prefix=torch.randn(4,192,14,14)
        self.tail=torch.randn(4,768,7,7)
        self.warm={"weight":torch.randn(3,768),"bias":torch.randn(3)}

    def test_module_shapes_and_finite_gradients(self):
        for module, args in ((PetalScaleCrossFusion(),(self.prefix,self.tail)),
                             (FlowerStructureAppearanceGate(),(self.tail,))):
            result=module(*args)
            self.assertEqual(tuple(result.shape),(4,768,7,7))
            result.square().mean().backward()
            for parameter in module.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_all_variants_start_from_same_warm_logits(self):
        tail=nn.Conv2d(192,768,kernel_size=2,stride=2)
        reference=FastViTFlowerSpecialized(copy.deepcopy(tail),self.warm,"baseline")(self.prefix)
        for variant in ("baseline","pscf","fsag","pscf_fsag"):
            model=FastViTFlowerSpecialized(copy.deepcopy(tail),self.warm,variant)
            logits=model(self.prefix)
            torch.testing.assert_close(logits,reference)

    def test_parameter_counts_and_combination(self):
        baseline=FastViTFlowerSpecialized(nn.Identity(),self.warm,"baseline")
        pscf=FastViTFlowerSpecialized(nn.Identity(),self.warm,"pscf")
        fsag=FastViTFlowerSpecialized(nn.Identity(),self.warm,"fsag")
        both=FastViTFlowerSpecialized(nn.Identity(),self.warm,"pscf_fsag")
        bp=sum(p.numel() for p in baseline.parameters())
        pp=sum(p.numel() for p in pscf.parameters())
        fp=sum(p.numel() for p in fsag.parameters())
        xp=sum(p.numel() for p in both.parameters())
        self.assertEqual(pp-bp,105505)
        self.assertEqual(fp-bp,74522)
        self.assertEqual(xp-bp,pp-bp+fp-bp)

if __name__=="__main__": unittest.main()
