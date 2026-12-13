"""CPU tests for moving-mask handoff, cut geometry and join policy."""
import unittest
import numpy as np

from gcib_dynamic import Sphere, mask, transfer, speeds
from gcib_merger import join_radius


class MovingTests(unittest.TestCase):
    def test_all_stencil_paths(self):
        for n in (96,144,162,180):
            s=Sphere(n)
            for cut in (mask(s,0.,.30,center=.065),mask(s,.39,.12),mask(s,.39,.15,True)):
                deep=cut.inside.copy()
                deep[cut.ghost]=False
                active=(~cut.inside).reshape(n,-1)
                halo=np.pad(deep.reshape(n,-1),4,mode='symmetric')
                for i in range(-4,5):
                    for j in range(-4,5):
                        if abs(i)+abs(j)<=4:
                            block=halo[4+i:4+i+n,4+j:4+j+n//2]
                            self.assertFalse(block[active].any())

    def test_newly_uncovered_and_shell(self):
        s=Sphere(144)
        old=mask(s,0.,.30,center=-.065)
        new=mask(s,0.,.30,center=.065)
        idx,exposed,covered=transfer(old,new)
        self.assertEqual(exposed,covered)
        self.assertGreater(exposed,0)
        state=np.ones(len(s.x))
        state[old.inside]=np.nan
        state[idx]=1
        self.assertTrue(np.isfinite(state[~new.inside]).all())
        self.assertTrue(np.isfinite(state[new.ghost]).all())
        self.assertEqual(len(idx),len(new.ghost)+exposed)

    def test_join(self):
        s=Sphere(162)
        before=mask(s,.39,.11)
        after=mask(s,.39,.14,True)
        self.assertFalse(before.inside[abs(s.z)<.1].any())
        self.assertTrue(after.inside[(abs(s.z)<.39)&(s.x<.14)].all())
        self.assertEqual(transfer(before,after)[1],0)
        self.assertIsNone(join_radius(dict(qualified=False,clearance=.25)))
        self.assertIsNone(join_radius(dict(qualified=True,clearance=.15)))
        self.assertAlmostEqual(join_radius(dict(qualified=True,clearance=.25)),.135)

    def test_relative_speeds(self):
        s=Sphere(96)
        a=np.zeros((len(s.r),31))
        a[:,[0,4,8,18,24]]=1
        v=speeds(s,mask(s,0.,.3),a,.1)
        np.testing.assert_allclose(v['light'],[-1.1,.9])
        np.testing.assert_allclose(v['longitudinal'],np.array([-1,1])*np.sqrt(4/3)-.1)


if __name__=='__main__':
    unittest.main()
