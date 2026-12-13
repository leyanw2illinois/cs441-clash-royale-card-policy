"""Load existing shadow code with a separately pinned ordinary-deck profile.

Avoid dependence on a cloud-placeholder LIVE hero/evolution profile. Original
source and profile are never modified. Override only the profile path AST.
"""
import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


def load_shadow(profile_directory):
  labels = ["hog-rider", "ice-spirit", "skeletons", "the-log", "cannon", "musketeer", "ice-golem", "fireball"]
  costs = [4, 1, 1, 2, 3, 4, 2, 4]
  profile = {"schema": "katacr.card_profile/v1", "policy_labels": labels,
    "cards": [{"policy_label": label, "live_variant": label, "elixir": cost} for label, cost in zip(labels, costs)],
    "provenance": "ordinary 2.6 deck explicitly declared in all five BBD replay JSONs; not live phone configuration"}
  path = Path(profile_directory) / "ordinary_bbd_profile.json"
  if not path.exists():
    path.write_text(json.dumps(profile, indent=2))
  elif json.loads(path.read_text()) != profile:
    raise ValueError("offline profile differs")
  source_path = Path(__file__).with_name("training_camp_shadow.py")
  source = source_path.read_bytes()
  tree = ast.parse(source, filename=str(source_path))
  replaced = 0
  for node in tree.body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CARD_PROFILE_PATH" for t in node.targets):
      node.value = ast.Call(func=ast.Name(id="Path", ctx=ast.Load()), args=[ast.Constant(value=str(path))], keywords=[])
      replaced += 1
  if replaced != 1:
    raise ValueError("shadow profile assignment changed; inspect instead of guessing")
  ast.fix_missing_locations(tree)
  spec = importlib.util.spec_from_file_location("training_camp_shadow", source_path)
  module = importlib.util.module_from_spec(spec)
  sys.modules["training_camp_shadow"] = module
  exec(compile(tree, str(source_path), "exec"), module.__dict__)
  module.OFFLINE_SOURCE_SHA256 = hashlib.sha256(source).hexdigest()
  return module
