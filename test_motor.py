import unittest,torch
from geometry import plane,circle,align,polar,harmonic
from run import reflect
from behavior import parse
from scenes import compass,sides,FIT,OLD,NEW
from transfer import CHECK,cases

class Tests(unittest.TestCase):
    def test_ring(self):
        x=torch.cat([circle,torch.ones(8,3)],1)
        p=plane(x)
        self.assertAlmostEqual(harmonic(x),1,places=5)
        for t in [-2,2]:
            y=polar(x.roll(-t,0),p)
            self.assertAlmostEqual(align(y,t),1,places=5)
            self.assertAlmostEqual(align(y,-t),-1,places=5)
            self.assertAlmostEqual(align(y),0,places=5)
    def test_reflection(self):
        x=torch.randn(8,40);c=x.mean(0);d=torch.randn(40)
        y=reflect(x,c,d)
        torch.testing.assert_close(reflect(y,c,d),x)
        torch.testing.assert_close((x-c).norm(dim=1),(y-c).norm(dim=1))
    def test_splits(self):
        self.assertEqual(len(set(FIT+OLD+NEW+CHECK)),32)
        rows=list(sides(OLD+NEW))
        self.assertEqual([r[2] for r in rows[:32]],[r[2] for r in rows[32:]])
        self.assertEqual(len(list(compass())),40)
        r=list(cases())
        for a,b in zip(r[48:64],r[64:80]):
            self.assertNotEqual(a[1],b[1])
            self.assertEqual(a[3],b[3])
    def test_final(self):
        self.assertEqual(parse('It is left.\n**Final: RIGHT**.'),'right')
        self.assertIsNone(parse('on the left'))
        self.assertIsNone(parse('Final: left or right'))
if __name__=='__main__':unittest.main()
