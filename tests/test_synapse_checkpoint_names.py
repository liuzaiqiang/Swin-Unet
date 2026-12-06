import json
import tempfile
import unittest
from pathlib import Path
from synapse_topk import evaluated_checkpoint_name, SYNAPSE_ORGANS
from checkpoint_policy import resolve_checkpoint

class OrganNames(unittest.TestCase):
    def test_filename_and_last_index(self):
        metrics = {"cases":12,"mean_dice":.8,"mean_hd95":19.12,"per_class":{n:[.81+i*.01,20.] for i,(_,n) in enumerate(SYNAPSE_ORGANS)}}
        name=evaluated_checkpoint_name(87,metrics,"last")
        self.assertEqual(name,"last_epoch_087_dice_80.00_hd95_19.12_Aorta81.00_GB82.00_KL83.00_KR84.00_Liver85.00_PC86.00_SP87.00_SM88.00.pth")
        cfg={"protocol":"author18-12_fixed_final_epoch","args":{"save_last":1}}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            self.assertEqual(resolve_checkpoint(root,cfg),root/"last.pth")
            (root/"last.json").write_text(json.dumps({"checkpoint":name}))
            self.assertEqual(resolve_checkpoint(root,cfg),root/name)
        metrics["cases"]=11
        with self.assertRaises(ValueError): evaluated_checkpoint_name(87,metrics)
