"""gh_pool.main end to end without pyarrow / torch: the corpus reader and the vocabulary are monkeypatched.
  ~/venvs/katacr-mac/bin/python -m unittest tests.test_gh_pool_glue -v   (from sim_tuning/)"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor" / "event_policy"))
import gh_core as gc                         # noqa: E402
import gh_pool as GP                         # noqa: E402
from tests.test_gh_core import payload, GHOST   # noqa: E402
from data import HOG26                       # noqa: E402


class TestPoolGlue(unittest.TestCase):
  def test_main(self):
    plays = [(100, "team", "hog-rider", 4500, 15000), (110, "team", "ice-golem", 4500, 9000),
             (120, "team", "cannon", 9000, 10000), (130, "opponent", "giant", 3500, 24000),
             (150, "opponent", "musketeer", 3500, 29000)]
    tags = [f"t{i}" for i in range(4000)]
    held = [t for t in tags if gc.in_holdout(t)]
    rows = [(t, json.dumps(payload(HOG26, GHOST, plays))) for t in tags]
    with tempfile.TemporaryDirectory() as td:
      td = Path(td)
      (td / "exclude_replay_tags.txt").write_text(held[0] + "\n")
      GP.payloads = lambda corpus, limit=None: iter(rows)
      GP.supported_cards = lambda: set(GHOST) | set(HOG26)
      sys.argv = ["gh_pool.py", "--corpus", str(td), "--outdir", str(td / "gh"), "--deck", "hog26"]
      GP.main()
      st = json.loads((td / "gh" / "pool_hog26.stats.json").read_text())
      E = [json.loads(l) for l in open(td / "gh" / "pool_hog26.jsonl")]
    self.assertEqual(st["counts"]["holdout"], len(held))
    self.assertEqual(st["counts"]["skip_excluded_tag"], 1)
    self.assertEqual(len(E), len(held) - 1)
    self.assertEqual(st["frame_check_ghost_troops_on_own_half"], 1.0)
    self.assertEqual([e["id"] for e in E], sorted((e["id"] for e in E), key=lambda i: (gc.holdout_hash(i), i)))
    self.assertTrue(all(e["tag"] in held and e["tag"] != held[0] for e in E))


if __name__ == "__main__":
  unittest.main()
