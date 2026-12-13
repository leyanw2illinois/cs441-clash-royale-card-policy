"""Add the 'opp' model variant to train_v2.py and eval_heldout.py (idempotent text patch)."""
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")


def sub(s, old, new, count=1):
  assert old in s, f"pattern not found: {old[:70]!r}"
  return s.replace(old, new, count)


p = root / "train_v2.py"
s = p.read_text()
if "StARformerOpp" not in s:
  s = sub(s, 'extra.add_argument("--model", choices=("base", "attr", "condpos"), default="base",',
          'extra.add_argument("--opp-cache", type=str, default="",\n'
          '                   help="dir of opponent-feature npz (opp_dataset.py) for --model opp; one per training episode")\n'
          'extra.add_argument("--model", choices=("base", "attr", "condpos", "opp"), default="base",')
  s = sub(s, "  ds_builder = CompactBuilder(npz, args.n_step)\n",
          "  if xargs.model == \"opp\":\n"
          "    from opp_dataset import OppBuilder\n"
          "    ds_builder = OppBuilder(npz, args.n_step, xargs.opp_cache)\n"
          "  else:\n"
          "    ds_builder = CompactBuilder(npz, args.n_step)\n")
  s = sub(s, "  else:\n    model = StARformer(StARConfig(**vars(args)))\n",
          "  elif xargs.model == \"opp\":\n"
          "    from starformer_opp import StARformerOpp\n"
          "    model = StARformerOpp(StARConfig(**vars(args)))\n"
          "  else:\n    model = StARformer(StARConfig(**vars(args)))\n")
  s = sub(s, '"card_attr_proj_l", "condpos_")', '"card_attr_proj_l", "condpos_", "opp_")')
  s = sub(s, 'if xargs.model in ("attr", "condpos"):', 'if xargs.model in ("attr", "condpos", "opp"):')
  p.write_text(s)

p = root / "eval_heldout.py"
s = p.read_text()
if "StARformerOpp" not in s:
  s = sub(s, '  p.add_argument("--tta", action="store_true",',
          '  p.add_argument("--opp-cache", default="", help="opponent-feature dir (opp_dataset.py) for opp models")\n'
          '  p.add_argument("--tta", action="store_true",')
  s = sub(s, "  b = CompactBuilder(files, 50)\n",
          "  if args.opp_cache:\n"
          "    from opp_dataset import OppBuilder\n"
          "    b = OppBuilder(files, 50, args.opp_cache)\n"
          "  else:\n"
          "    b = CompactBuilder(files, 50)\n")
  s = sub(s, "    else:\n      model = StARformer(StARConfig(**cfg))\n",
          "    elif cfg.get(\"model_variant\", \"base\") == \"opp\":\n"
          "      from starformer_opp import StARformerOpp\n"
          "      model = StARformerOpp(StARConfig(**cfg))\n"
          "    else:\n      model = StARformer(StARConfig(**cfg))\n")
  s = sub(s, '               "elixir": np.zeros((B, L), np.int32)}\n',
          '               "elixir": np.zeros((B, L), np.int32)}\n'
          '    if cfg.get("model_variant", "base") == "opp":\n'
          '      from opp_features import F_TOTAL\n'
          '      dummy_s["opp"] = np.zeros((B, L, F_TOTAL), np.float32)\n')
  s = sub(s, '             "cards": np.stack([f[2] for f in frames]), "elixir": np.array([f[3] for f in frames], np.int32)}\n',
          '             "cards": np.stack([f[2] for f in frames]), "elixir": np.array([f[3] for f in frames], np.int32)}\n'
          '        if hasattr(b, "opp"):\n'
          '          s["opp"] = b.opp[idx]\n')
  p.write_text(s)
print("patched")
