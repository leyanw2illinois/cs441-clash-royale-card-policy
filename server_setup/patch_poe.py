"""Add the PoE placement loss (--poe-prior / --poe-beta) to setup/train_v2.py (idempotent text patch).

Position loss with a prior: CE of the joint  log_softmax(y)[y] + log_softmax(x)[x] + beta * log prior(y, x | card)
(normalized over the 576 cells) at the expert cell, the card being the expert's (teacher forcing).  The y / x heads
then learn what the card's placement histogram does not already say; decode with the same prior.
No new parameters; with --poe-prior unset the script behaves exactly as before.
"""
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
p = root / "train_v2.py"
s = p.read_text()


def sub(s, old, new):
  assert s.count(old) == 1, f"pattern count {s.count(old)}: {old[:80]!r}"
  return s.replace(old, new)


if "poe_logprior" not in s:
  shutil.copy(p, root / "train_v2.before_poe.py")
  s = sub(s, 'extra.add_argument("--extra-cache", type=str, default="",',
          'extra.add_argument("--poe-prior", type=str, default="",\n'
          '                   help="placement prior JSON {cards: {card: 32x18 probs}}; position loss = CE of the joint "\n'
          '                        "softmax(y) x softmax(x) x prior(expert card)**beta (product of experts)")\n'
          'extra.add_argument("--poe-beta", type=float, default=1.0)\n'
          'extra.add_argument("--extra-cache", type=str, default="",')
  s = sub(s, "def make_model_step(model, max_delay, delay_all=True, condpos=False, mask_empty=False):",
          'POE_CARD_NAMES = ("cannon", "empty", "fireball", "hog-rider", "ice-golem", "ice-spirit", "ice-spirit-evolution",\n'
          '                  "musketeer", "skeletons", "skeletons-evolution", "the-log")\n'
          "\n\n"
          "def load_poe_logprior(path, n_cards):\n"
          '  """(n_cards, 32, 18) log placement prior per policy card id; evolutions use the base card, others uniform."""\n'
          '  pri = json.load(open(path))["cards"]\n'
          "  lp = np.full((max(n_cards, len(POE_CARD_NAMES)), 32, 18), -np.log(32 * 18), np.float32)\n"
          "  for i, n in enumerate(POE_CARD_NAMES):\n"
          '    b = n.replace("-evolution", "")\n'
          "    if b in pri:\n"
          "      q = np.asarray(pri[b], np.float64)\n"
          "      lp[i] = np.log(q / q.sum()).astype(np.float32)\n"
          "  return lp\n"
          "\n\n"
          "def make_model_step(model, max_delay, delay_all=True, condpos=False, mask_empty=False, poe_logprior=None,\n"
          "                    poe_beta=1.0):")
  s = sub(s, "      else:\n        loss_pos = ce(y, y_pos[..., 0], mask) + ce(x, y_pos[..., 1], mask)\n",
          "      elif poe_logprior is not None:   # product of experts with the expert card's placement prior\n"
          "        ty, tx = y_pos[..., 0], y_pos[..., 1]\n"
          "        valid = ((ty >= 0) & (ty < 32) & (tx >= 0) & (tx < 18)).reshape(-1)\n"
          "        cell = jnp.clip(ty, 0, 31) * 18 + jnp.clip(tx, 0, 17)\n"
          '        pcard = jnp.take_along_axis(s["cards"], jnp.clip(y_select + 1, 0, 4)[..., None], -1)[..., 0]\n'
          "        lp = jnp.asarray(poe_logprior)[jnp.clip(pcard, 0, poe_logprior.shape[0] - 1)]\n"
          "        jl = jax.nn.log_softmax(y)[..., :, None] + jax.nn.log_softmax(x)[..., None, :] + poe_beta * lp\n"
          "        jflat = jl.reshape(jl.shape[0], jl.shape[1], 32 * 18)\n"
          "        loss_pos = ce(jflat, cell, mask & valid)\n"
          "      else:\n        loss_pos = ce(y, y_pos[..., 0], mask) + ce(x, y_pos[..., 1], mask)\n")
  s = sub(s, "      if condpos:\n        _, f_p = acc(jflat, cell, mask)",
          "      if condpos or poe_logprior is not None:\n        _, f_p = acc(jflat, cell, mask)")
  s = sub(s, '  if xargs.delay_loss_all or xargs.model == "condpos" or xargs.mask_empty_target:\n'
             "    model.model_step = make_model_step(model, args.max_delay, delay_all=xargs.delay_loss_all,\n"
             '                                       condpos=xargs.model == "condpos", mask_empty=xargs.mask_empty_target)\n',
          "  poe_lp = load_poe_logprior(xargs.poe_prior, args.n_cards) if xargs.poe_prior else None\n"
          '  if xargs.delay_loss_all or xargs.model == "condpos" or xargs.mask_empty_target or poe_lp is not None:\n'
          "    model.model_step = make_model_step(model, args.max_delay, delay_all=xargs.delay_loss_all,\n"
          '                                       condpos=xargs.model == "condpos", mask_empty=xargs.mask_empty_target,\n'
          "                                       poe_logprior=poe_lp, poe_beta=xargs.poe_beta)\n"
          "  if poe_lp is not None:   # recorded with the run: decode with the same prior and beta\n"
          "    args.poe_prior, args.poe_beta = str(Path(xargs.poe_prior).resolve()), float(xargs.poe_beta)\n")
  p.write_text(s)
  print("patched")
else:
  print("already patched")
