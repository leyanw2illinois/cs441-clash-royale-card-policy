import unittest
from ios.export_training_window import clip_plan


class WindowExportTests(unittest.TestCase):
  def test_irregular_timing_is_preserved_not_assigned_constant_fps(self):
    rows=[{"frame":i,"elapsed_seconds":t}for i,t in enumerate((0,.1,.5,.55,1.2,2.))]
    selected,durations=clip_plan(rows,.2,1.)
    self.assertEqual([r["frame"]for r in selected],[1,2,3])
    self.assertAlmostEqual(durations[0],.3)
    self.assertAlmostEqual(durations[1],.05)
    self.assertAlmostEqual(durations[2],.65)
    self.assertAlmostEqual(sum(durations),1.)

  def test_range_outside_source_and_duplicate_times_are_rejected(self):
    rows=[{"elapsed_seconds":t}for t in (0,1,2)]
    for start,duration in ((-1,1),(1,2),(0,31),(0,0)):
      with self.assertRaises(ValueError):clip_plan(rows,start,duration)
    with self.assertRaises(ValueError):clip_plan([{"elapsed_seconds":0}]*3,0,1)


if __name__=="__main__":unittest.main()
