"""Opponent-play detection / opponent feature vector used by the 'opp' policy variant."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ios" / "server_training"))
import opp_features as of  # noqa: E402

UNITS = ["king-tower", "queen-tower", "hog-rider", "skeleton", "fireball", "witch", "musketeer"]
KING, QUEEN, HOG, SKEL, FB, WITCH, MUSK = range(7)


def run(frames, dt=0.2):
  det = of.OppPlayDetector(UNITS)
  out = []
  for i, units in enumerate(frames):
    cls = np.array([u[0] for u in units], np.int64)
    bel = np.array([u[1] for u in units], np.int64)
    xy = np.array([u[2] for u in units], np.float32).reshape(-1, 2)
    out += det.update(i * dt, cls, bel, xy)
  return out


def towers():
  return [(KING, 1, (9, 2)), (QUEEN, 1, (3, 5)), (QUEEN, 1, (14, 5))]


def test_new_enemy_troop_on_enemy_half_is_one_play_after_confirmation():
  frames = [towers()] * 3 + [towers() + [(HOG, 1, (14, 12 + 0.3 * k))] for k in range(6)]
  ev = run(frames)
  assert [(c, round(t, 1)) for _, t, c in ev] == [("hog-rider", 0.6)]
  assert ev[0][0] == 5          # emitted on the third sighting (causal)


def test_flicker_and_own_units_are_not_plays():
  hog = (HOG, 1, (14, 12))
  frames = [towers()] * 2 + [towers() + [hog]] * 4 + [towers()] * 2 + [towers() + [hog]] * 4
  frames += [towers() + [(MUSK, 0, (9, 25))]] * 5          # own musketeer
  assert [c for _, _, c in run(frames)] == ["hog-rider"]


def test_troop_appearing_deep_on_our_half_is_not_a_play_but_spell_is():
  frames = [towers()] * 2 + [towers() + [(MUSK, 1, (9, 26)), (FB, 1, (9, 26))]] * 4
  assert [c for _, _, c in run(frames)] == ["fireball"]


def test_witch_spawned_skeletons_are_not_plays():
  w = (WITCH, 1, (9, 10))
  frames = [towers()] * 2 + [towers() + [w]] * 4 + [towers() + [w, (SKEL, 1, (8, 11)), (SKEL, 1, (10, 11))]] * 4
  assert [c for _, _, c in run(frames)] == ["witch"]


def test_feature_vector_elixir_and_cycle():
  tr = of.OppTracker()
  tr.step(0.0, 0, ())
  assert tr.elixir == 5.0
  tr.step(2.8, 3, ["hog-rider"])            # +1 then -4
  assert abs(tr.elixir - 2.0) < 1e-6
  v = tr.features()
  assert v.shape == (of.F_TOTAL,) and v[2] == 1.0
  ids = v[-of.F_IDS:]
  assert ids[0] == of.card_id("hog-rider") and ids[0] > 0
  tr.step(200.0, 250, [])                  # capped at 10
  assert tr.elixir == 10.0


UNITS2 = ["king-tower", "queen-tower", "hog-rider", "skeleton", "goblin", "spear-goblin", "barbarian", "bomb", "zap",
          "poison", "battle-ram", "musketeer", "knight"]
(K2, Q2, HOG2, SKEL2, GOB2, SPEAR2, BARB2, BOMB2, ZAP2, POISON2, RAM2, MUSK2, KNIGHT2) = range(len(UNITS2))


def run2(frames, dt=0.2, **kw):
  det = of.make_detector(UNITS2, version=2, **kw)
  out = []
  for i, units in enumerate(frames):
    out += det.update(i * dt, np.array([u[0] for u in units], np.int64), np.array([u[1] for u in units], np.int64),
                      np.array([u[2] for u in units], np.float32).reshape(-1, 2))
  return [c for _, _, c in out]


def towers2():
  return [(K2, 1, (9, 2)), (Q2, 1, (3, 5)), (Q2, 1, (14, 5))]


def test_v1_is_default_and_unchanged():
  assert type(of.make_detector(UNITS)) is of.OppPlayDetector
  assert type(of.OppLiveFeatures(UNITS).det) is of.OppPlayDetector
  assert type(of.OppLiveFeatures(UNITS2, version=2).det) is of.OppPlayDetectorV2


def test_v2_plain_troop_play_matches_v1():
  frames = [towers2()] * 3 + [towers2() + [(HOG2, 1, (14, 12 + 0.3 * k))] for k in range(6)]
  assert run2(frames) == ["hog-rider"]


def test_v2_bomb_and_noisy_spells_are_not_plays_but_poison_is():
  frames = [towers2()] * 2 + [towers2() + [(BOMB2, 1, (9, 20)), (ZAP2, 1, (4, 22))]] * 4
  assert run2(frames) == []
  frames = [towers2()] * 2 + [towers2() + [(POISON2, 1, (4, 22))]] * 4
  assert run2(frames) == ["poison"]


def test_v2_goblins_landing_on_our_half_are_goblin_barrel():
  gob = [(GOB2, 1, (3, 24)), (GOB2, 1, (4, 24)), (GOB2, 1, (3.5, 25))]
  frames = [towers2()] * 2 + [towers2() + gob] * 5
  assert run2(frames) == ["goblin-barrel"]


def test_v2_goblins_with_spear_goblins_are_goblin_gang():
  units = [(GOB2, 1, (3, 12)), (GOB2, 1, (5, 12)), (SPEAR2, 1, (4, 9))]
  frames = [towers2()] * 2 + [towers2() + units] * 5
  assert run2(frames) == ["goblin-gang"]


def test_v2_multi_unit_cards_need_two_units():
  frames = [towers2()] * 2 + [towers2() + [(SKEL2, 1, (8, 12))]] * 10
  assert run2(frames) == []
  frames = [towers2()] * 2 + [towers2() + [(SKEL2, 1, (8, 12)), (SKEL2, 1, (10, 12))]] * 10
  assert run2(frames) == ["skeletons"]


def test_v2_lone_barbarian_is_barbarian_barrel_unless_a_ram_died_there():
  frames = [towers2()] * 2 + [towers2() + [(BARB2, 1, (4, 12 + 0.2 * k))] for k in range(12)]
  assert run2(frames) == ["barbarian-barrel"]
  ram = [towers2() + [(RAM2, 1, (14, 8 + 0.5 * k))] for k in range(8)]
  after = [towers2() + [(BARB2, 1, (14.5, 12)), (BARB2, 1, (13.5, 12))]] * 10
  assert run2([towers2()] * 2 + ram + after) == ["battle-ram"]
  after1 = [towers2() + [(BARB2, 1, (14.5, 12))]] * 10
  assert run2([towers2()] * 2 + ram + after1) == ["battle-ram"]


def test_v2_relabel_and_own_flicker_are_not_plays():
  knight = (KNIGHT2, 1, (9, 10))
  frames = [towers2()] * 2 + [towers2() + [knight]] * 6 + [towers2() + [knight, (MUSK2, 1, (9.5, 10.5))]] * 5
  assert run2(frames) == ["knight"]
  own_hog = (HOG2, 0, (14, 12))
  frames = [towers2() + [own_hog]] * 2 + [towers2() + [own_hog, (HOG2, 1, (14.3, 12.2))]] * 5
  assert run2(frames) == []


def test_live_helper_matches_batch_detector():
  rng = np.random.default_rng(0)
  frames = []
  for i in range(60):
    units = towers()
    if i >= 10:
      units = units + [(HOG, 1, (14, 12 + 0.2 * (i - 10)))]
    if i >= 30 and rng.random() < 0.8:
      units = units + [(MUSK, 1, (4, 10))]
    frames.append(units)
  batch_frames = [(i * 0.5, np.array([u[0] for u in f]), np.array([u[1] for u in f]),
                   np.array([u[2] for u in f], np.float32)) for i, f in enumerate(frames)]
  feats, ev = of.episode_opp_features([f[0] for f in batch_frames], [0] * 60,
                                      [f[1:] for f in batch_frames], UNITS)
  live = of.OppLiveFeatures(UNITS)
  infos = lambda f: [{"cls": c, "bel": b, "xy": np.array(p, np.float32)} for c, b, p in f]
  lf = np.stack([live.update_from_unit_infos(i * 0.5, 0, infos(f)) for i, f in enumerate(frames)])
  assert np.array_equal(feats, lf)
  assert [c for _, _, c in ev] == ["hog-rider", "musketeer"]


# ---------------------------------------------------------------- detector v3 (2026-11-16)
UNITS3 = ["king-tower", "queen-tower", "knight", "musketeer", "miner"]
K3, Q3, KNIGHT3, MUSK3, MINER3 = range(len(UNITS3))


def run3(frames, version=3, dt=0.2):
  det = of.make_detector(UNITS3, version=version)
  out = []
  for i, units in enumerate(frames):
    out += det.update(i * dt, np.array([u[0] for u in units], np.int64), np.array([u[1] for u in units], np.int64),
                      np.array([u[2] for u in units], np.float32).reshape(-1, 2))
  return [c for _, _, c in out]


def towers3():
  return [(K3, 1, (9, 2)), (Q3, 1, (3, 5)), (Q3, 1, (14, 5))]


def test_v3_miner_first_seen_on_our_half_is_a_play():
  frames = [towers3()] * 2 + [towers3() + [(MINER3, 1, (14, 24))]] * 5
  assert run3(frames, version=2) == []
  assert run3(frames) == ["miner"]
  knight = [towers3()] * 2 + [towers3() + [(KNIGHT3, 1, (14, 24))]] * 5      # other troops still need the enemy half
  assert run3(knight) == []


def test_v3_second_unit_next_to_a_living_one_is_a_play_but_a_relabel_is_not():
  knight = (KNIGHT3, 1, (9, 10))
  both = [towers3()] * 2 + [towers3() + [knight]] * 6 + [towers3() + [knight, (MUSK3, 1, (9.5, 10.5))]] * 5
  assert run3(both, version=2) == ["knight"]
  assert run3(both) == ["knight", "musketeer"]
  swap = [towers3()] * 2 + [towers3() + [knight]] * 6 + [towers3() + [(MUSK3, 1, (9.5, 10.5))]] * 5   # knight gone
  assert run3(swap) == ["knight"]


def test_v3_does_not_change_v1_or_v2():
  assert type(of.make_detector(UNITS3, version=3)) is of.OppPlayDetectorV3
  assert type(of.make_detector(UNITS2, version=2)) is of.OppPlayDetectorV2
  assert of.V2_RULES == ("never", "spells", "goblin", "relabel", "own", "group", "barrel")
