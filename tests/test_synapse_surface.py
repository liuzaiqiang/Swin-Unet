"""CPU regression against the project's pinned MedPy 0.5.2."""
import unittest
import numpy as np
from medpy.metric import binary
from synapse_surface import surface_metrics


class ExactSurfaceTest(unittest.TestCase):
    def test_unequal_surfaces_and_crop(self):
        rng = np.random.default_rng(42)
        for i in range(12):
            p = np.zeros((24,28,32), bool)
            g = p.copy()
            p[2:12,2:12,3:14] = rng.random((10,10,11)) > .7
            g[8:17,8:20,9:19] = rng.random((9,12,10)) > .5
            if i % 2 == 0:
                p[0,0,0] = True
            for spacing in (None, (2.5,.8,1.3)):
                expected = (binary.hd95(p,g,voxelspacing=spacing),
                            binary.assd(p,g,voxelspacing=spacing))
                np.testing.assert_allclose(surface_metrics(p,g,spacing), expected, rtol=0, atol=1e-12)
        with self.assertRaises(ValueError):
            surface_metrics(p,np.zeros_like(p))
