import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from normalize_video_timing import grid_indices,validate_grid


class NormalizationTimingTests(unittest.TestCase):
    def test_causal_grid_never_shows_source_frame_early(self):
        source=[Fraction(0),Fraction(1,24),Fraction(1,12),Fraction(1,8)]
        indices=grid_indices(source)
        self.assertEqual(indices,[0,2,3,4])
        for pts,index in zip(source,indices):
            self.assertGreaterEqual(Fraction(index,30),pts)
            self.assertLess(Fraction(index,30)-pts,Fraction(1,30))
        self.assertEqual(validate_grid(source,[Fraction(i,30) for i in range(5)]),indices)

    def test_vfr_source_is_not_treated_as_average_rate(self):
        source=[Fraction(0),Fraction(1,30),Fraction(3,30),Fraction(7,30)]
        self.assertEqual(grid_indices(source),[0,1,3,7])
        self.assertEqual(validate_grid(source,[Fraction(i,30) for i in range(8)]),[0,1,3,7])

    def test_missing_last_frame_and_irregular_grid_are_rejected(self):
        with self.assertRaises(ValueError):validate_grid([Fraction(0),Fraction(1)], [Fraction(i,30) for i in range(30)])
        with self.assertRaises(ValueError):validate_grid([Fraction(0)], [Fraction(0),Fraction(1,29)])
        with self.assertRaises(ValueError):validate_grid([Fraction(0),Fraction(1,100),Fraction(1,50)], [Fraction(i,30) for i in range(2)])


if __name__=='__main__':unittest.main()
