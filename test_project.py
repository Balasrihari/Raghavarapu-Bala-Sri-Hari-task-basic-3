import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from pipeline import FaceDetector, Predictor, enhance, variants, annotate
from evaluate import clean_manifest, summarize

class ProjectTests(unittest.TestCase):
    def test_transforms(self):
        im=np.full((100,120,3),140,np.uint8)
        v=dict(variants(im,(20,20,60,60)))
        self.assertEqual(v['low_light'].dtype,np.uint8)
        self.assertLess(v['low_light'].mean(),im.mean())
        self.assertGreater(v['bright_light'].mean(),im.mean())
        self.assertTrue(np.all(v['partial_occlusion'][50:80,20:80]==100))
        self.assertEqual(enhance(im).shape,im.shape)
        self.assertTrue(np.all(im==140))
    def test_blank_and_annotation(self):
        im=np.zeros((120,120,3),np.uint8)
        self.assertEqual(FaceDetector().boxes(im),[])
        self.assertEqual(annotate(im,[]).shape,im.shape)
    def test_missing_models(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError): Predictor(d)
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); cv2.imwrite(str(p/'a.png'),np.zeros((60,60,3),np.uint8))
            (p/'b.png').write_bytes((p/'a.png').read_bytes())
            (p/'manifest.csv').write_text('image,age_group,gender_label\na.png,25-32,\nb.png,25-32,\nmissing.png,25-32,\n')
            clean,bad=clean_manifest(p/'manifest.csv')
            self.assertEqual(len(clean),1); self.assertEqual(len(bad),2)
    def test_metrics(self):
        # Artificial fixture only: not model inference.
        data=pd.DataFrame([dict(condition='original',method='baseline',detected=True,true_age='25-32',pred_age='25-32',true_gender='',pred_gender='Male'),dict(condition='original',method='baseline',detected=False,true_age='38-43',pred_age='No face',true_gender='',pred_gender='No face')])
        row=summarize(data).iloc[0]
        self.assertEqual(row.age_accuracy,.5); self.assertEqual(row.detection_rate,.5)
        self.assertTrue(np.isnan(row.gender_label_accuracy))

if __name__=='__main__': unittest.main()
