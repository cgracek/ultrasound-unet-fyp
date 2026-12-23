import copy, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import dataset_experiments as d

class DatasetChecks(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name); self.root=root
        self.addCleanup(patch.stopall)
        patch('dataset_experiments.ROOT',root).start(); patch('multipatient.PROJECT',root).start()
        labels=['aorta','hepatic vein','inferior vena cava','liver','ribs','right kidney','vertebrae']
        for i in range(3):
            p=root/'data/raw_exports'/f'case{i}'; p.mkdir(parents=True)
            (p/'manifest.json').write_text(json.dumps({'labels':dict.fromkeys(labels,''),'video_sha256':f'synthetic{i}'}))
        self.spec={'labels':labels,'sessions':[{'patient':f'P{i}','split':'train' if i<2 else 'val','export':f'data/raw_exports/case{i}','frames':3} for i in range(3)]}

    def test_valid_and_patient_guard(self):
        d.validate(self.spec)
        x=copy.deepcopy(self.spec); x['sessions'][2]['patient']=x['sessions'][0]['patient']
        with self.assertRaises(ValueError): d.validate(x)

    def test_no_test_access_or_duplicate_video(self):
        x=copy.deepcopy(self.spec); x['sessions'][2]['split']='test'
        with self.assertRaises(ValueError): d.validate(x)
        x=copy.deepcopy(self.spec); x['sessions'][2]['export']=x['sessions'][0]['export']
        with self.assertRaises(ValueError): d.validate(x)

    def test_fingerprint_detects_data_change(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'frame'; p.write_bytes(b'first')
            r=[{'patient':'P0','session':'synthetic_session','frame':1,'split':'train','absolute_path':str(p)}]
            a=d.fingerprint(r,self.spec); p.write_bytes(b'second')
            self.assertNotEqual(a,d.fingerprint(r,self.spec))

if __name__=='__main__': unittest.main()
