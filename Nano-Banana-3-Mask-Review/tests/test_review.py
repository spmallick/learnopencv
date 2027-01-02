import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from pycocotools.coco import COCO

from figures import details
from masks import (PAIRS, annotation, area, audit, box, check_targets, encode,
                   export_example, load_scene, ring_control, select, validate)
from reviewer import key, load_decisions, write_reviewer


class TestReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.photo, cls.ids = load_scene()
        cls.rows = [audit(cls.ids, i) for i in range(1, 11)]
        cls.four = select(cls.ids, PAIRS[3])["masks"]["pair"]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def test_shape_and_seven(self):
        self.assertEqual(self.ids.shape, (795, 1060))
        sample = self.rows[3]
        self.assertEqual(sample["label"], 5)
        self.assertEqual(sample["sizes"], [18110, 3897] + [1]*7)
        self.assertEqual(sample["rules"]["raw"]["bbox"], [413, 0, 598, 782])
        self.assertEqual(box(self.four), [817, 0, 194, 159])
        self.assertEqual(area(self.four), 22007)
        self.assertEqual(sample["rules"]["raw"]["area"], 22014)

    def test_all_four_rules(self):
        for name, metrics in dict(raw=(20, 10, 4), largest=(7, 0, 3),
                                  minimum=(20, 10, 4), pair=(20, 10, 0)).items():
            r = [s["rules"][name] for s in self.rows]
            self.assertEqual((sum(x["hits"] for x in r),sum(x["hits"]==2 for x in r),
                              sum(len(x["other_marks"]) for x in r)), metrics)
        self.assertEqual(self.rows[1]["rules"]["minimum"]["outside_pair"],5276)
        self.assertEqual(self.rows[1]["rules"]["minimum"]["other_marks"],[])
        self.assertEqual(self.rows[4]["rules"]["largest"]["other_marks"],[44])
        self.assertEqual(self.rows[4]["picked_sizes"],[12603,1734])

    def test_pair_gates(self):
        check_targets({i:select(self.ids,p)["masks"]["pair"] for i,p in enumerate(PAIRS,1)})
        for changed in ((914,60), (15,110), (161,66)):
            bad = self.four.copy()
            bad[changed[1],changed[0]] ^= True
            with self.assertRaises(ValueError):
                check_targets({4:bad})

    def test_unknown_label_and_bridge(self):
        m=np.array([[0,1,2,1],[0,0,1,0]],dtype=np.uint8)
        for points in [[(0,0),(0,1)],[(1,0),(2,0)],[(1,0),(3,0)],[(-1,0),(1,0)]]:
            with self.assertRaises(ValueError):
                select(m,points)

    def test_ring_control_figure(self):
        figure = dict(details(self.photo, self.ids))["05-ring-control"]
        self.assertEqual(figure.size, (1598, 528))
        # The magnified crop in the middle panel shows both extra and missed pixels.
        panel = np.asarray(figure)[:, figure.width // 3:2 * figure.width // 3]
        for color in ((255, 124, 83), (92, 254, 215)):
            self.assertTrue(np.any(np.all(panel == color, axis=2)), color)

    def test_coco_loader(self):
        _,pred,ref=ring_control()
        self.assertEqual((area(pred & ~ref),area(ref & ~pred),area(ref)),(134,262,155368))
        for scene,i,mask in [("ring",1,ref),("logs",4,self.four)]:
            path=export_example(self.out,scene,{i:mask})
            with contextlib.redirect_stdout(io.StringIO()):
                db=COCO(str(path))
                self.assertEqual(db.getAnnIds(),[i])
                np.testing.assert_array_equal(db.annToMask(db.loadAnns([i])[0]),mask)
        with self.assertRaises(ValueError):
            export_example(self.out,"ring",{1:pred})

    def test_bad_export(self):
        for mask in [np.zeros((2,2)),np.ones((2,3))*255,np.ones((2,2,2))]:
            with self.assertRaises(ValueError):
                encode(mask)
        d=json.loads(export_example(self.out,'logs',{4:self.four}).read_text())
        d["annotations"][0]["area"]+=1
        with self.assertRaises(ValueError):
            validate(d,{4:self.four})

    def test_decisions(self):
        file=self.out/'test.json'
        rows=[dict(log=i,status="pending",toggle=[]) for i in range(1,11)]
        rows[3].update(status='accept',area=area(self.four),bbox=box(self.four))
        rows[7].update(status='flag')
        record=dict(version=1,key=key(self.ids),decisions=rows)
        file.write_text(json.dumps(record))
        selected=load_decisions(self.ids,file)
        self.assertEqual(list(selected),[4])
        np.testing.assert_array_equal(selected[4],self.four)
        for toggles in [[1,1],[-1],[self.ids.size],[0]]:
            rows[3].update(toggle=toggles)
            file.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                load_decisions(self.ids,file)
        rows[3].update(toggle=[])
        file.write_text(json.dumps(record))
        with self.assertRaises(ValueError):
            load_decisions(self.ids+1,file)

    def test_standalone_page(self):
        s=write_reviewer(self.ids,self.out/'review.html').read_text()
        self.assertIn(key(self.ids),s)
        self.assertNotIn('/*DATA*/',s)
        self.assertIn('Profpcde',s)


if __name__=='__main__':
    unittest.main()
