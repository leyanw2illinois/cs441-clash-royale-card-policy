import unittest
from ios.record_training_stream import jpeg_frames


class RecorderTests(unittest.TestCase):
  def test_fragmented_jpegs_preserve_exact_source_bytes(self):
    first=b"\xff\xd8first\xff\xd9"
    second=b"\xff\xd8second\xff\xd9"
    stream=b"header"+first+b"multipart"+second
    self.assertEqual(list(jpeg_frames([stream[i:i+1]for i in range(len(stream))])),[first,second])

  def test_many_frames_in_one_chunk_and_truncated_tail(self):
    frame=b"\xff\xd8payload\xff\xd9"
    self.assertEqual(list(jpeg_frames([frame*3+b"\xff\xd8truncated"])),[frame]*3)

  def test_oversized_incomplete_frame_is_rejected(self):
    with self.assertRaises(ValueError):list(jpeg_frames([b"\xff\xd8"+bytes(8*1024*1024)]))


if __name__=="__main__":unittest.main()
