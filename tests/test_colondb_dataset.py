import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from datasets.dataset_colondb import ColonDBDataset, check_disjoint, binary_scores


class ColonDBTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def pair(self, split, name, value=255, shape=(19, 31)):
        folder = self.root / split
        for side in ("images", "masks"):
            (folder / side).mkdir(parents=True, exist_ok=True)
        rgb = np.zeros((*shape, 3), dtype=np.uint8)
        rgb[:, :, 0] = 128
        mask = np.zeros(shape, dtype=np.uint8)
        mask[2:8, 3:15] = value
        Image.fromarray(rgb).save(folder / "images" / (name + ".jpg"))
        Image.fromarray(mask).save(folder / "masks" / (name + ".png"))

    def test_train_eval_shapes_and_values(self):
        self.pair("train", "a")
        self.pair("val", "b", value=1)
        train = ColonDBDataset(self.root, "train", augmentation=True)
        val = ColonDBDataset(self.root, "val")
        check_disjoint(train, val)
        image, mask, name = train[0]
        self.assertEqual(image.shape, (3, 224, 224))
        self.assertEqual(mask.shape, (224, 224))
        self.assertEqual(name, "a.png")
        self.assertTrue(set(np.unique(mask)) <= {0, 1})
        self.assertEqual(val[0][1].shape, (19, 31))
        self.assertEqual(int(val[0][1].sum()), 72)

    def test_overlap(self):
        self.pair("train", "a")
        self.pair("test", "A")
        with self.assertRaises(ValueError):
            check_disjoint(ColonDBDataset(self.root, "train"), ColonDBDataset(self.root, "test"))

    def test_unmatched(self):
        self.pair("train", "a")
        self.pair("train", "b")
        (self.root / "train/masks/b.png").unlink()
        with self.assertRaises(ValueError):
            ColonDBDataset(self.root, "train")

    def test_metrics(self):
        self.assertEqual(binary_scores([0, 0], [0, 0]), (1., 1.))
        self.assertEqual(binary_scores([1, 1, 0], [1, 0, 1]), (.5, 1/3))
        self.assertEqual(binary_scores([0, 0], [0, 1]), (0., 0.))


if __name__ == "__main__":
    unittest.main()
