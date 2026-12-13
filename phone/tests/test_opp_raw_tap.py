"""Opt-in raw-box tap of the event backend (2026-11-19): ios/raw_box_tap.py, ios/opp_raw_iface.py,
EventPolicyBackend.observe_raw_frame, --event-opp-detector {v2,v3,raw} / --event-opp-raw-impl.

Default must stay exactly as before (v2, no tap); raw mode only adds opponent plays; the tap never changes what the
tracker receives.  Run: ~/venvs/katacr-mac/bin/python -m unittest tests.test_opp_raw_tap"""
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ios"))
sys.path.insert(0, str(ROOT / "ios/server_training"))
import event_policy_backend as epb  # noqa: E402
import opp_raw_iface as ori  # noqa: E402
import raw_box_tap as rbt  # noqa: E402

SCRIPT = ROOT / "ios/training_camp_live.py"
SPEC = importlib.util.spec_from_file_location("training_camp_live_for_raw_tap", SCRIPT)
live = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = live
SPEC.loader.exec_module(live)

KATACR = Path("/Users/leyanwang/tools/KataCR")
RAWBOXES = Path("/Users/leyanwang/tools/KataCR-perception-cache/20261117_rawboxes/sar_rec1/rawboxes.npz")
HAND = ["cannon", "hog-rider", "ice-golem", "fireball"]


class FakePolicy:
  def __init__(self):
    self.own, self.opp = [], []

  def reset(self):
    self.own, self.opp = [], []

  def own_play(self, t, card, x, y):
    self.own.append((t, card, x, y))

  def opp_play(self, t, card, x, y):
    self.opp.append((t, card, x, y))


class FakeRaw:
  def __init__(self, events=(), wants_tracked=False):
    self.events, self.calls = list(events), []
    if wants_tracked:
      self.wants_tracked = True

  def update(self, t, cls, bel, conf, xyxy, own_plays=(), **kw):
    self.calls.append({"t": t, "cls": cls, "bel": bel, "conf": conf, "xyxy": xyxy, "own": own_plays, **kw})
    out, self.events = self.events, []
    return out


def info(time_s=30, elixir=7):
  return {"time": time_s, "elixir": elixir, "cards": ["the-log"] + HAND}


def boxes(*rows):
  return np.array(rows, np.float32).reshape(-1, 7)


def raw_backend(det):
  b = epb.EventPolicyBackend(FakePolicy())
  b.raw_opp_detector_factory = lambda: det
  b.raw_opp_detector = det
  b.raw_detector_name = "fake"
  return b


# ------------------------------------------------------------------ interface module
class TestInterface(unittest.TestCase):
  def test_centre_cells_is_katacr_pixel2cell_of_the_centre(self):
    rng = np.random.default_rng(0)
    xyxy = np.sort(rng.uniform(0, 576, (500, 4)).astype(np.float32).reshape(500, 2, 2), 1).reshape(500, 4)
    got = ori.centre_cells(xyxy)
    self.assertEqual((got.shape, got.dtype), ((500, 2), np.float32))
    if not KATACR.exists():
      self.skipTest("KataCR checkout not found")
    src = (KATACR / "katacr/policy/perceptron/utils.py").read_text()
    start, end = src.index("background_size = "), src.index("def xyxy2center")
    ns = {"np": np}
    exec(src[start:end], ns)                             # KataCR's own grid constants + pixel2cell, verbatim
    pixel2cell = ns["pixel2cell"]
    cen = np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2], 1)
    np.testing.assert_array_equal(got, pixel2cell(cen))

  def test_centre_cells_reproduces_the_rawboxes_cell_columns(self):
    if not RAWBOXES.exists():
      self.skipTest("rawboxes.npz not found")
    B = np.load(RAWBOXES)["boxes"][:20000]
    np.testing.assert_array_equal(ori.centre_cells(B[:, 1:5]), B[:, 12:14])

  def test_frame_arrays_split_the_post_nms_layout(self):
    cls, bel, conf, xyxy = ori.frame_arrays(boxes([1, 2, 3, 4, 0.9, 17, 1], [5, 6, 7, 8, 0.5, 3, 0]))
    self.assertEqual(cls.tolist(), [17, 3]); self.assertEqual(bel.tolist(), [1, 0])
    self.assertEqual(cls.dtype, np.int64); self.assertEqual(conf.dtype, np.float32)
    np.testing.assert_allclose(conf, [0.9, 0.5]); np.testing.assert_array_equal(xyxy[1], [5, 6, 7, 8])
    cls, bel, conf, xyxy = ori.frame_arrays(np.zeros((0, 7), np.float32))
    self.assertEqual((len(cls), xyxy.shape), (0, (0, 4)))

  def test_valid_event(self):
    self.assertTrue(ori.valid_event((10.0, "giant", (3.0, 4.0)), 11.0))
    self.assertTrue(ori.valid_event((10.0, "giant", None), 10.0))
    for bad in ((12.0, "giant", None), (float("nan"), "giant", None), (10.0, "", None), (10.0, 5, None),
                (10.0, "giant", (float("inf"), 1.0)), (10.0, "giant", (1.0,)), (10.0, "giant"), None, "x"):
      self.assertFalse(ori.valid_event(bad, 11.0), msg=repr(bad))

  def test_registry(self):
    self.assertIn(ori.DEFAULT_RAW_DETECTOR, ori.RAW_DETECTORS)
    with self.assertRaises(ValueError):
      ori.make_raw_detector("nope", ["a"])
    ori.RAW_DETECTORS["_test"] = lambda names: FakeRaw()            # a later V5 is one such line
    try:
      self.assertIsInstance(ori.make_raw_detector("_test", ["a"]), FakeRaw)
      ori.RAW_DETECTORS["_bad"] = lambda names: object()
      with self.assertRaises(TypeError):
        ori.make_raw_detector("_bad", ["a"])
    finally:
      ori.RAW_DETECTORS.pop("_test", None); ori.RAW_DETECTORS.pop("_bad", None)


class TestV4Adapter(unittest.TestCase):
  def setUp(self):
    import opp_clock as oc
    import opp_features as of
    self.oc = oc
    self.names = sorted(of.U) + ["clock"]
    self.clock, self.hog = self.names.index("clock"), self.names.index("hog-rider")

  def px(self, cx, cy, w=20.0, h=20.0):
    x = cx * ori.CELL_SIZE_PX[0] + ori.GRID_ORIGIN_PX[0]; y = cy * ori.CELL_SIZE_PX[1] + ori.GRID_ORIGIN_PX[1]
    return [x - w / 2, y - h / 2, x + w / 2, y + h / 2]

  def frames(self):
    out = []
    for k in range(12):                                   # an enemy hog with its deploy clock at cell (5, 9)
      t = 20.0 + 0.4 * k
      rows = [self.px(5.54, 9.71) + [0.94, self.clock, 1], self.px(5.0, 8.9) + [0.9, self.hog, 1]]
      b = boxes(*rows)
      out.append((t, b[:, 5].astype(np.int64), b[:, 6].astype(np.int64), b[:, 4], b[:, :4]))
    return out

  def test_same_events_as_v4_on_centre_cells(self):
    ad = ori.V4RawAdapter(self.names, variant="none")
    ref = self.oc.OppPlayDetectorV4(self.names, variant="none")
    a_out, r_out = [], []
    for t, cls, bel, conf, xyxy in self.frames():
      a_out += ad.update(t, cls, bel, conf, xyxy, ())
      r_out += ref.update(t, cls, bel, conf, ori.centre_cells(xyxy), own_plays=())
    self.assertEqual(len(r_out), 1)
    self.assertEqual(a_out, [(float(ts), c, (float(x), float(y))) for ts, c, x, y in r_out])
    t0, card, pos = a_out[0]
    self.assertEqual((t0, card, pos), (20.0, "hog-rider", (5.0, 9.0)))

  def test_own_tap_times_are_shifted_to_the_deploy_clock(self):
    ad = ori.V4RawAdapter(self.names, variant="none")
    seen = []
    ad.det.update = lambda t, cls, bel, conf, xy, own_plays=(), tracked=None: seen.append(own_plays) or []
    ad.update(30.0, [], [], [], np.zeros((0, 4), np.float32), ((10.0, "cannon", 8, 21),))
    self.assertEqual(seen[0], [(10.0 + ori.OWN_TAP_TO_CLOCK_S, "cannon", 8, 21)])
    # our own play (tap 19.0 -> clock 20.0) at the same cell is not reported as the opponent's
    ad = ori.V4RawAdapter(self.names, variant="none")
    out = []
    for t, cls, bel, conf, xyxy in self.frames():
      out += ad.update(t, cls, bel, conf, xyxy, ((19.0, "hog-rider", 5, 9),))
    self.assertEqual(out, [])

  def test_registry_entries_build_v4(self):
    for name in ("v4_clock", "v4_full"):
      det = ori.make_raw_detector(name, self.names)
      self.assertIsInstance(det.det, self.oc.OppPlayDetectorV4)
      self.assertTrue(det.wants_tracked)
    self.assertEqual(ori.make_raw_detector("v4_clock", self.names).det.variant, "clock")


# ------------------------------------------------------------------ tap
class FakeResults:
  def __init__(self, x, path="", names=None, boxes=None):
    self.boxes = boxes


def fake_combo():
  return types.SimpleNamespace(CRResults=FakeResults)


class FakeDetector:
  """ComboDetector.infer stand-in: builds CRResults(boxes=post-NMS) and then 'tracks' (mutates) them."""

  def __init__(self, mod, rows):
    self.mod, self.rows, self.seen_by_tracker = mod, rows, None

  def infer(self, x, pil=False):
    preds = np.array(self.rows, np.float32).reshape(-1, 7)
    self.result = self.mod.CRResults(x, path="", names={}, boxes=preds)
    self.seen_by_tracker = self.result.boxes
    self.result.boxes[:, 0] += 1000.0                  # the tracker rewrites the result afterwards
    return self.result


class TestRawBoxTap(unittest.TestCase):
  def test_captures_post_nms_boxes_once_without_changing_the_result(self):
    mod = fake_combo()
    det = FakeDetector(mod, [[1, 2, 3, 4, 0.9, 7, 1]])
    tap = rbt.RawBoxTap(det, combo_module=mod)
    res = det.infer("img")
    self.assertIsInstance(res, FakeResults)                # the original class, not a wrapper type
    self.assertIs(det.seen_by_tracker, res.boxes)          # the tracker got the very same object
    got = tap.take()
    np.testing.assert_array_equal(got, np.float32([[1, 2, 3, 4, 0.9, 7, 1]]))   # copy taken before the tracker's edit
    self.assertIsNone(tap.take())                          # once only
    mod.CRResults("x", boxes=np.ones((1, 7)))              # not inside infer: not recorded
    self.assertIsNone(tap.take())
    self.assertEqual(tap.stats["infer_calls"], 1); self.assertEqual(tap.stats["captured"], 1)
    tap.uninstall()
    self.assertIs(mod.CRResults, FakeResults)
    self.assertNotIn("infer", vars(det))

  def test_restores_an_instance_level_infer_wrapper(self):
    mod = fake_combo()
    det = FakeDetector(mod, [])
    timed = det.infer
    det.infer = timed                                      # e.g. the runtime's stage timer
    tap = rbt.RawBoxTap(det, combo_module=mod)
    self.assertIsNot(det.infer, timed)
    det.infer("img")
    self.assertEqual(tap.take().shape, (0, 7))             # a frame with no boxes still yields an (empty) frame
    tap.uninstall()
    self.assertIs(det.infer, timed)

  def test_new_infer_drops_older_boxes_and_refuses_double_install(self):
    mod = fake_combo()
    det = FakeDetector(mod, [[1, 2, 3, 4, 0.9, 7, 1]])
    tap = rbt.RawBoxTap(det, combo_module=mod)
    det.infer("a"); det.rows = [[5, 6, 7, 8, 0.8, 3, 0]]; det.infer("b")
    np.testing.assert_array_equal(tap.take()[:, 0], [5])
    with self.assertRaises(RuntimeError):
      rbt.RawBoxTap(FakeDetector(mod, []), combo_module=mod)
    tap.uninstall()

  def test_a_failing_copy_never_breaks_perception(self):
    class Bad:
      def detach(self):
        raise RuntimeError("boom")

    mod = fake_combo()

    class D:
      def infer(self, x):
        return mod.CRResults(x, boxes=Bad())

    d = D()
    tap = rbt.RawBoxTap(d, combo_module=mod)
    self.assertIsInstance(d.infer("img"), FakeResults)
    self.assertIsNone(tap.take())
    self.assertEqual(tap.stats["errors"], 1)
    tap.uninstall()

  def test_torch_tensor_is_copied(self):
    try:
      import torch
    except ImportError:
      self.skipTest("torch not available")
    mod = fake_combo()

    class D:
      def infer(self, x):
        preds = torch.tensor([[1.0, 2, 3, 4, 0.5, 9, 1]])
        r = mod.CRResults(x, boxes=preds)
        preds[0, 0] = 99.0
        return r

    d = D()
    tap = rbt.RawBoxTap(d, combo_module=mod)
    d.infer("img")
    got = tap.take()
    self.assertEqual((got.dtype, got[0, 0]), (np.float32, 1.0))
    tap.uninstall()

  def test_katacr_combo_detector_still_builds_crresults_from_the_post_nms_boxes(self):
    src = KATACR / "katacr/yolov8/combo_detect.py"
    if not src.exists():
      self.skipTest("KataCR checkout not found")
    text = src.read_text()
    self.assertEqual(text.count("CRResults("), 1)
    self.assertIn("i = torchvision.ops.nms(preds[:, :4], preds[:, 4], iou_threshold=self.iou_thre)\n    preds = preds[i]\n"
                  "    # self.result will be used in `cr_on_predict_postprocess_end`\n"
                  "    self.result = CRResults(x, path=\"\", names=idx2unit, boxes=preds)", text)


# ------------------------------------------------------------------ backend
class TestBackendRawFrame(unittest.TestCase):
  def test_default_backend_has_no_raw_detector(self):
    b = epb.EventPolicyBackend(FakePolicy())
    self.assertIsNone(b.raw_opp_detector); self.assertIsNone(b.raw_opp_detector_factory)
    b.observe_tick(info(), {"unit_infos": []}, 100.0)
    self.assertEqual(b.observe_raw_frame(boxes([1, 2, 3, 4, 0.9, 7, 1]), 100.0), 0)
    self.assertEqual((b.policy.opp, b.opp_plays), ([], []))

  def test_raw_frame_reaches_the_detector_on_the_backend_clock_and_events_reach_the_policy(self):
    det = FakeRaw(events=[(30.2, "giant", (8.7, 3.2)), (30.3, "hog-rider", None), (99.0, "future", None),
                          ("bad",), (30.4, "zap", (-5.0, 40.0))])
    b = raw_backend(det)
    self.assertEqual(b.observe_raw_frame(boxes([1, 2, 3, 4, 0.9, 7, 1]), 99.0), 0)   # no clock yet
    self.assertEqual(b.raw_stats["no_clock"], 1)
    b.observe_tick(info(time_s=30), {"unit_infos": []}, 100.0)
    b.note_own_play("cannon", (8, 21), 100.5)
    n = b.observe_raw_frame(boxes([1, 2, 3, 4, 0.9, 7, 1], [5, 6, 7, 8, 0.4, 3, 0]), 100.6)
    self.assertEqual(n, 3)
    c = det.calls[-1]
    self.assertAlmostEqual(c["t"], 30.6)
    self.assertEqual(c["cls"].tolist(), [7, 3]); self.assertEqual(c["bel"].tolist(), [1, 0])
    self.assertEqual(c["xyxy"].shape, (2, 4)); self.assertEqual(c["own"], ((30.5, "cannon", 8, 21),))
    self.assertNotIn("tracked", c)                                   # detector did not ask for it
    self.assertEqual(b.policy.opp, [(30.2, "giant", 8, 3), (30.3, "hog-rider", 8, 8), (30.4, "zap", 0, 31)])
    self.assertEqual(b.opp_plays, b.policy.opp)
    self.assertEqual(b.raw_stats["bad_events"], 2)
    self.assertEqual(b.observe_raw_frame(None, 101.0), 0)
    self.assertEqual(b.raw_stats["no_boxes"], 1)

  def test_tracked_units_only_for_the_same_frame_and_only_when_wanted(self):
    det = FakeRaw(wants_tracked=True)
    b = raw_backend(det)
    units = {"unit_infos": [{"cls": 5, "bel": 1, "xy": [3.0, 4.0]}, {"cls": None, "bel": 1, "xy": [1, 1]}]}
    b.observe_tick(info(time_s=30), units, 100.0)
    b.observe_raw_frame(boxes(), 100.0)
    cls, bel, xy = det.calls[-1]["tracked"]
    self.assertEqual((cls.tolist(), bel.tolist(), xy.tolist()), ([5], [1], [[3.0, 4.0]]))
    b.observe_raw_frame(boxes(), 100.4)                               # a frame that was not ready
    self.assertIsNone(det.calls[-1]["tracked"])
    b.observe_tick(info(time_s=31), units, 101.0)
    b.observe_raw_frame(boxes(), 101.2)                               # stale tick of another frame
    self.assertIsNone(det.calls[-1]["tracked"])

  def test_reset_episode_builds_a_fresh_raw_detector(self):
    made = []
    b = epb.EventPolicyBackend(FakePolicy())
    b.raw_opp_detector_factory = lambda: made.append(FakeRaw()) or made[-1]
    b.reset_episode()
    self.assertIs(b.raw_opp_detector, made[-1])
    b.reset_episode()
    self.assertEqual(len(made), 2); self.assertIs(b.raw_opp_detector, made[1])

  def test_v3_selection_and_v2_default(self):
    import opp_features as of
    names = sorted(of.U)
    self.assertIsInstance(epb.make_opp_detector(names), of.OppPlayDetectorV2)
    self.assertNotIsInstance(epb.make_opp_detector(names), of.OppPlayDetectorV3)
    self.assertIsInstance(epb.make_opp_detector(names, version=3), of.OppPlayDetectorV3)
    self.assertIsInstance(epb.OppFeed(names, presence=True, version=3).det, of.OppPlayDetectorV3)
    self.assertNotIsInstance(epb.OppFeed(names, presence=True).det, of.OppPlayDetectorV3)

  def test_v3_reports_positions_like_v2(self):
    import opp_features as of
    names = sorted(of.U)
    giant = names.index("giant")
    for version in (2, 3):
      det = epb.make_opp_detector(names, version=version)
      out = det.update(9.6, np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 2), np.float32))  # first frame
      for k in range(6):
        out += det.update(10.0 + 0.4 * k, np.array([giant]), np.array([1]), np.array([[4.0, 5.0 + 0.1 * k]], np.float32))
      self.assertEqual([(t, c) for t, c, _p in out], [(10.0, "giant")], msg=str(version))
      self.assertEqual(out[0][2], (4.0, 5.0))

  def test_load_validates_the_selection(self):
    root = epb.DEFAULT_EVENT_POLICY_ROOT
    if not (root / "live_policy.py").exists():
      self.skipTest("event_policy not found")
    try:
      if str(root) not in sys.path:
        sys.path.insert(0, str(root))
      import live_policy  # noqa: F401
    except Exception as exc:                                         # pragma: no cover
      self.skipTest(f"live_policy not importable here: {exc}")
    bad = [dict(opp_detector_version="v9"), dict(opp_detector_version="raw", presence_fallback=True),
           dict(opp_detector_version="v2", raw_detector="v4_clock"), dict(opp_detector_version="v3", use_opp_detector=False),
           dict(opp_detector_version="raw", use_opp_detector=False)]
    for kw in bad:
      with self.assertRaises(ValueError, msg=str(kw)):
        epb.EventPolicyBackend.load(Path("/nonexistent/c.pt"), Path("/nonexistent/t.pt"), 0.1, unit_list=["a"], **kw)


# ------------------------------------------------------------------ runner
class TestRunner(unittest.TestCase):
  def base(self, tmp):
    card, timing = Path(tmp) / "c.pt", Path(tmp) / "t.pt"
    card.write_bytes(b"x"); timing.write_bytes(b"y")
    return ["--policy-backend", "event", "--event-card-ckpt", str(card), "--event-timing-ckpt", str(timing)]

  def test_default_is_v2_and_no_raw_impl(self):
    args = live.parse_args([])
    self.assertEqual((args.event_opp_detector, args.event_opp_raw_impl), ("v2", None))
    self.assertEqual(live.EVENT_OPP_DETECTOR_CHOICES, ("v2", "v3", "raw"))

  def test_flag_combinations(self):
    with tempfile.TemporaryDirectory() as tmp:
      base = self.base(tmp)
      self.assertEqual(live.parse_args(base).event_opp_detector, "v2")
      self.assertEqual(live.parse_args(base + ["--event-opp-detector", "v3"]).event_opp_detector, "v3")
      args = live.parse_args(base + ["--event-opp-detector", "v3", "--event-opp-plays", "detector+presence"])
      self.assertEqual(args.event_opp_plays, "detector+presence")
      args = live.parse_args(base + ["--event-opp-detector", "raw"])
      self.assertEqual(args.event_opp_raw_impl, ori.DEFAULT_RAW_DETECTOR)
      self.assertEqual(live.parse_args(base + ["--event-opp-detector", "raw", "--event-opp-raw-impl", "v4_full"]
                                       ).event_opp_raw_impl, "v4_full")
      for bad in (["--event-opp-detector", "raw", "--event-opp-raw-impl", "nope"],
                  ["--event-opp-raw-impl", "v4_clock"],
                  ["--event-opp-detector", "raw", "--event-opp-plays", "detector+presence"],
                  ["--event-opp-detector", "raw", "--event-arena-looks"],
                  ["--event-opp-detector", "v3", "--event-opp-plays", "none"],
                  ["--event-opp-detector", "raw", "--event-opp-plays", "none"]):
        with self.assertRaises(ValueError, msg=str(bad)):
          live.parse_args(base + bad)
    for bad in (["--event-opp-detector", "raw"], ["--event-opp-detector", "v3"]):
      with self.assertRaises(ValueError):                             # needs the event backend
        live.parse_args(bad)

  def test_runtime_refuses_raw_with_arena_looks(self):
    with self.assertRaises(ValueError):
      live.LiveModelRuntime(source_root=Path("."), checkpoint_root=Path("."), paddleocr_root=Path("."),
                            policy_dir=Path("."), policy_epoch=1, rtg=3.0, torch_device="cpu", decision_stride=1,
                            policy_backend="event", event_arena_looks=True, event_policy={"opp_detector": "raw"})

  def test_process_wrapper_hands_this_frames_boxes_to_the_backend(self):
    mod = fake_combo()
    det = FakeDetector(mod, [[1, 2, 3, 4, 0.9, 7, 1]])

    class R(live.LiveModelRuntime):
      def process(self, captured):                                    # stands in for the real perception step
        if captured.run_infer:
          det.infer(captured.image)
        return "tick"

    runtime = object.__new__(R)
    runtime.raw_tap = rbt.RawBoxTap(det, combo_module=mod)
    raw = FakeRaw()
    runtime.policy = raw_backend(raw)
    runtime.policy.observe_tick(info(), {"unit_infos": []}, 50.0)
    det.infer("stale")                                                # e.g. an unrelated earlier infer
    det.rows = [[9, 9, 9, 9, 0.7, 2, 1]]
    C = lambda run: types.SimpleNamespace(image="img", captured_monotonic=50.5, run_infer=run)
    self.assertEqual(runtime._process_with_raw_tap(C(True)), "tick")
    self.assertEqual(raw.calls[-1]["cls"].tolist(), [2])
    det.infer("stale2")
    self.assertEqual(runtime._process_with_raw_tap(C(False)), "tick")  # no infer this frame: nothing handed over
    self.assertEqual(len(raw.calls), 1)
    self.assertEqual(runtime.policy.raw_stats["no_boxes"], 1)
    runtime.raw_tap.uninstall()

  def test_raw_mode_is_never_installed_for_the_default_backend(self):
    src = SCRIPT.read_text()
    self.assertIn('if getattr(self.policy, "raw_opp_detector_factory", None) is not None:', src)
    self.assertIsNone(epb.EventPolicyBackend(FakePolicy()).raw_opp_detector_factory)
    self.assertEqual(src.count("self.process = self._process_with_raw_tap"), 1)


# ------------------------------------------------------------------ V5 / V5.1 entries (2026-11-19 follow-up)
def rawbox_frames(n_frames=400, start=0):
  """Frames of the recorded rec1 dump as the live tap delivers them: (t = pts, (N,7) rows kept by the combo NMS)."""
  npz = np.load(RAWBOXES)
  B, F = npz["boxes"], npz["frames"]
  B = B[B[:, 14] > 0]
  out = []
  for n, pts in F[start:start + n_frames, :2]:
    b = B[B[:, 0] == n]
    b = b[np.argsort(-b[:, 5], kind="stable")]
    out.append((float(pts), np.concatenate([b[:, 1:5], b[:, 5:6], b[:, 6:7], b[:, 7:8]], 1).astype(np.float32)))
  return out


class TestV51Adapter(unittest.TestCase):
  def setUp(self):
    if not KATACR.exists():
      self.skipTest("KataCR checkout not found")
    src = (KATACR / "katacr/constants/label_list.py")
    ns = {}
    exec(src.read_text().split("unit2idx")[0], ns)                 # unit_list only (no katacr imports)
    self.names = list(ns["unit_list"])

  def test_registry_entries(self):
    import opp_v5
    import opp_v51
    for name, cls in (("v5", opp_v5.OppPlayDetectorV5), ("v51", opp_v51.OppPlayDetectorV51)):
      det = ori.make_raw_detector(name, self.names)
      self.assertIsInstance(det, ori.CellsRawAdapter)
      self.assertIsInstance(det.det, cls)
      self.assertEqual(det.own_shift_s, 0.0)
      self.assertFalse(getattr(det, "wants_tracked", False))       # V5 takes no tracked units
    self.assertEqual(ori.DEFAULT_RAW_DETECTOR, "v4_clock")          # defaults unchanged

  def test_v51_card_names_are_the_policy_vocabulary(self):
    import opp_v51
    ck = Path("/Volumes/TOSHIBA EXT/CR/CR re/event_policy/frozen/pre_v3.pt")
    if not ck.exists():
      self.skipTest("frozen policy not found")
    import torch
    vocab = set(torch.load(ck, map_location="cpu", weights_only=False)["vocab"])
    self.assertTrue(set(opp_v51.POLICY_CARDS) <= vocab, sorted(set(opp_v51.POLICY_CARDS) - vocab))

  def test_adapter_equals_direct_v51_on_recorded_frames(self):
    if not RAWBOXES.exists():
      self.skipTest("rawboxes.npz not found")
    import opp_v51
    frames = rawbox_frames(450)
    own = ((30.0, "hog-rider", 4, 14), (45.0, "cannon", 9, 22))
    ad = ori.make_raw_detector("v51", self.names)
    ref = opp_v51.OppPlayDetectorV51(self.names)
    a_out, r_out = [], []
    for t, b in frames:
      cls, bel, conf, xyxy = ori.frame_arrays(b)
      known = tuple(o for o in own if o[0] <= t)
      a_out += [(t, e) for e in ad.update(t, cls, bel, conf, xyxy, known)]
      r_out += [(t, e) for e in ref.update(t, cls, bel, conf.astype(float),
                                           ori.centre_cells(xyxy).astype(float), own_plays=list(known))]
    self.assertGreater(len(r_out), 3)
    self.assertEqual([(t, (float(ts), c, (float(x), float(y)))) for t, (ts, c, x, y) in r_out], a_out)
    for t, (t0, card, pos) in a_out:
      self.assertTrue(ori.valid_event((t0, card, pos), t))
      self.assertIn(card, opp_v51.POLICY_CARDS)

  def test_v51_through_the_backend_uses_seen_time_and_unshifted_tap_times(self):
    if not RAWBOXES.exists():
      self.skipTest("rawboxes.npz not found")
    seen_own = []
    b = epb.EventPolicyBackend(FakePolicy())
    det = ori.make_raw_detector("v51", self.names)
    inner = det.det.update
    det.det.update = lambda t, cls, bel, conf, xy, own_plays=(): seen_own.append(list(own_plays)) or inner(
      t, cls, bel, conf, xy, own_plays=own_plays)
    b.raw_opp_detector_factory = lambda: det
    b.raw_opp_detector = det
    frames = rawbox_frames(450)
    b.observe_tick(info(time_s=0), {"unit_infos": []}, 1000.0)       # clock: game t = mono - 1000
    b.note_own_play("hog-rider", (4, 14), 1030.0)
    for t, rows in frames:
      b.observe_raw_frame(rows, 1000.0 + t)
    self.assertEqual(seen_own[-1], [(30.0, "hog-rider", 4, 14)])     # exact tap time, no shift
    ev = det.det.events
    self.assertEqual(len(b.policy.opp), len(ev))
    for (t0, card, x, y), e in zip(b.policy.opp, ev):
      self.assertEqual((t0, card, x, y), (float(e["t_seen"]), e["card"], e["x"], e["y"]))   # seen time, not known
      self.assertLessEqual(e["t_seen"], e["t_known"])


class TestRawDetectorFailureStopsTheLoop(unittest.TestCase):
  """An exception inside the raw detector leaves ResidentBattleLoop.run (fail closed): no input after it."""

  def test_exception_in_raw_detector_ends_the_run_without_further_input(self):
    sys.path.insert(0, str(ROOT / "tests"))
    import live_e2e_support as e2e
    h = e2e.Harness(world_kwargs=dict(elixir=10.0), seed_full_queue=True)
    at_raise = {}

    class Boom:
      def __init__(self):
        self.calls = 0

      def update(self, t, cls, bel, conf, xyxy, own_plays=()):
        self.calls += 1
        if len(h.backend.own_plays) >= 1 and "n" not in at_raise:      # after our first confirmed play
          at_raise["n"] = len(h.input_calls())
          raise RuntimeError("injected raw detector failure")
        return []

    boom = Boom()
    h.backend.raw_opp_detector_factory = lambda: boom
    h.backend.raw_opp_detector = boom
    inner = h.runtime.process

    def process(captured):                                          # = LiveModelRuntime._process_with_raw_tap
      tick = inner(captured)
      h.backend.observe_raw_frame(np.zeros((0, 7), np.float32), float(captured.captured_monotonic))
      return tick

    h.runtime.process = process
    with tempfile.TemporaryDirectory() as tmp:
      out = h.run(Path(tmp) / "run", max_actions=3, max_seconds=20.0)
    self.assertIsNone(out["result"])
    self.assertEqual(out["error"], ("RuntimeError", "injected raw detector failure"))
    self.assertIn("n", at_raise)
    self.assertGreater(at_raise["n"], 0)                            # one play was sent before
    self.assertEqual(len(h.input_calls()), at_raise["n"])           # nothing sent after the exception


# ------------------------------------------------------------------ sent-but-unconfirmed own plays (raw mode)
def katacr_unit_list():
  ns = {}
  exec((KATACR / "katacr/constants/label_list.py").read_text().split("unit2idx")[0], ns)
  return list(ns["unit_list"])


class TestSentOwnPlays(unittest.TestCase):
  def test_sent_tap_reaches_the_raw_detector_once_and_never_the_policy(self):
    det = FakeRaw()
    b = raw_backend(det)
    b.observe_tick(info(time_s=30), {"unit_infos": []}, 100.0)
    b.note_sent_own_play("hog-rider", (5, 20), 100.5)
    b.note_sent_own_play("hog-rider", (5, 20), 100.5)                 # repeated: no duplicate
    b.observe_raw_frame(boxes(), 101.0)
    self.assertEqual(det.calls[-1]["own"], ((30.5, "hog-rider", 5, 20),))
    self.assertEqual(b.policy.own, [])                                # the policy hears only confirmed plays
    b.note_own_play("hog-rider", (5, 20), 100.5)                      # confirmed: same gesture end, card, cell
    b.observe_raw_frame(boxes(), 101.5)
    self.assertEqual(det.calls[-1]["own"], ((30.5, "hog-rider", 5, 20),))
    self.assertEqual(b.raw_sent_own, [])
    b.note_sent_own_play("cannon", (8, 21), 102.0)
    b.reset_episode()
    self.assertEqual(b.raw_sent_own, [])

  def test_noop_outside_raw_mode(self):
    b = epb.EventPolicyBackend(FakePolicy())
    b.observe_tick(info(time_s=30), {"unit_infos": []}, 100.0)
    b.note_sent_own_play("hog-rider", (5, 20), 100.5)
    self.assertEqual(b.raw_sent_own, [])
    runtime = object.__new__(live.LiveModelRuntime)                   # no raw tap: the runtime hook does nothing
    runtime.policy = object()
    runtime.note_own_play_sent("hog-rider", (5, 20), 100.5)

  def test_blocking_execute_notes_the_sent_tap_right_after_the_gesture(self):
    src = SCRIPT.read_text()
    i = src.index("    tap2_done_monotonic = time.monotonic()\n    note_sent = getattr(self.runtime, \"note_own_play_sent\", None)")
    self.assertLess(i, src.index("verification_started = time.perf_counter()"))


class TestSentOwnPlayEndToEnd(unittest.TestCase):
  """Fake WDA + real ResidentBattleLoop (blocking, slow verification so frames are perceived before the play is
  confirmed) + real EventPolicyBackend + real V5.1.  Our hog's deploy clock (labelled enemy, the risky case) and unit
  are on the frames from 1 s after the tap.  With the sent-tap note V5.1 must not report a hog-rider for the
  opponent; without it (control) it does, so the test can fail."""

  def run_case(self, note_sent):
    if not KATACR.exists():
      self.skipTest("KataCR checkout not found")
    sys.path.insert(0, str(ROOT / "tests"))
    import live_e2e_support as e2e
    names = katacr_unit_list()
    ck, hog = names.index("clock"), names.index("hog-rider")
    cell = (5, 20)
    h = e2e.Harness(prefs=("hog-rider",), cells={"hog-rider": cell}, p_play=lambda t: 0.9 if t >= 23.0 else 0.0,
                    world_kwargs=dict(elixir=10.0, behaviours=[{"refill": 3.6}], slow_frames={n: 0.72 for n in range(1, 400)}),
                    seed_full_queue=True)
    h.runtime.fast_hand_confirmation = False
    det = ori.make_raw_detector("v51", names)
    h.backend.raw_opp_detector_factory = lambda: det
    h.backend.raw_opp_detector = det
    if note_sent:
      h.runtime.raw_tap = types.SimpleNamespace(stats={})          # marks raw mode for the runtime hook / row log
      h.runtime.note_own_play_sent = types.MethodType(live.LiveModelRuntime.note_own_play_sent, h.runtime)
    inner = h.runtime.process
    fed = []

    def px(cx, cy, w=24.0):
      x = cx * ori.CELL_SIZE_PX[0] + 4; y = cy * ori.CELL_SIZE_PX[1] + 82
      return [x - w / 2, y - w / 2, x + w / 2, y + w / 2]

    def process(captured):                                          # = LiveModelRuntime._process_with_raw_tap
      tick = inner(captured)
      t = float(captured.captured_monotonic)
      rows = []
      for play in h.world.plays:
        if play["t"] + 0.9 <= t <= play["t"] + 5.5:
          rows += [px(cell[0] + 0.54, cell[1] + 0.71) + [0.94, ck, 1], px(cell[0], cell[1] - 0.6) + [0.9, hog, 1]]
      fed.append((t, len(h.backend.own_plays), len(rows)))
      h.backend.observe_raw_frame(np.array(rows, np.float32).reshape(-1, 7), t)
      return tick

    h.runtime.process = process
    with tempfile.TemporaryDirectory() as tmp:
      out = h.run(Path(tmp) / "run", max_actions=1, max_seconds=20.0)
    return h, det, out, fed

  def test_sent_but_unconfirmed_own_play_is_not_reported_as_the_opponents(self):
    h, det, out, fed = self.run_case(note_sent=True)
    self.assertIsNone(out["error"], out["error"])
    self.assertEqual(len(h.backend.own_plays), 1)                      # the play was confirmed
    self.assertTrue(any(n_own == 0 and n_rows > 0 for _t, n_own, n_rows in fed),
                    "clock frames must arrive before the confirmation")
    self.assertEqual([e for e in det.det.events if e["card"] == "hog-rider"], [])
    self.assertEqual(h.backend.raw_sent_own, [])                      # converted, not duplicated

  def test_control_without_the_sent_note_reports_our_hog(self):
    h, det, out, fed = self.run_case(note_sent=False)
    self.assertTrue(any(n_own == 0 and n_rows > 0 for _t, n_own, n_rows in fed))
    self.assertTrue(any(e["card"] == "hog-rider" for e in det.det.events), det.det.events)


class TestV52Entry(unittest.TestCase):
  def test_v52_entry_is_lazy_and_loads_when_the_file_exists(self):
    self.assertIn("v52", ori.RAW_DETECTORS)                           # registering never imports opp_v52
    if not (ROOT / "ios/server_training/opp_v52.py").exists():
      self.skipTest("opp_v52.py not written yet")
    if not KATACR.exists():
      self.skipTest("KataCR checkout not found")
    import opp_v52
    det = ori.make_raw_detector("v52", katacr_unit_list())
    self.assertIsInstance(det, ori.CellsRawAdapter)
    self.assertIsInstance(det.det, opp_v52.OppPlayDetectorV52)
    if RAWBOXES.exists():
      names = katacr_unit_list()
      ref = opp_v52.OppPlayDetectorV52(names)
      a_out, r_out = [], []
      for t, b in rawbox_frames(300):
        cls, bel, conf, xyxy = ori.frame_arrays(b)
        a_out += det.update(t, cls, bel, conf, xyxy, ())
        r_out += ref.update(t, cls, bel, conf.astype(float), ori.centre_cells(xyxy).astype(float), own_plays=[])
      self.assertEqual(a_out, [(float(ts), c, (float(x), float(y))) for ts, c, x, y in r_out])


if __name__ == "__main__":
  unittest.main()
