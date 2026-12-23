import copy, json, tempfile, unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from multipatient import validate_spec, evaluate, report, Pairs, PROJECT
from train import UNet
from training_visuals import save_visuals

class Checks(unittest.TestCase):
    def test_patient_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); labels=['aorta','hepatic vein','inferior vena cava','liver','ribs','right kidney','vertebrae']
            for i in range(3):
                p=root/f'case{i}'; p.mkdir(); (p/'manifest.json').write_text(json.dumps({'labels':dict.fromkeys(labels,''),'video_sha256':f'synthetic{i}'}))
            s={'labels':labels,'sessions':[{'patient':f'P{i}','split':'train' if i<2 else 'val','export':f'case{i}'} for i in range(3)]}
            with patch('multipatient.PROJECT',root):
                validate_spec(s)
                bad=copy.deepcopy(s); bad['sessions'][2]['patient']='P0'
                with self.assertRaises(ValueError): validate_spec(bad)
                bad=copy.deepcopy(s); bad['sessions'][2]['export']='case0'
                with self.assertRaises(ValueError): validate_spec(bad)

    def test_metric_extremes(self):
        class Fixed(torch.nn.Module):
            def __init__(self,sign): super().__init__(); self.sign=sign
            def forward(self,x): return torch.ones(x.shape[0],7,*x.shape[2:])*self.sign
        labels=[str(i) for i in range(7)]
        loader=DataLoader(TensorDataset(torch.zeros(2,1,8,8,dtype=torch.uint8),torch.ones(2,7,8,8,dtype=torch.bool)),batch_size=2)
        for sign,score in [(1,1.),(-1,0.)]:
            result=evaluate(Fixed(sign),loader,labels,torch.device('cpu'))
            self.assertEqual(result['mean_dice_present_labels'],score)
            self.assertEqual(result['by_label']['0']['iou'],score)

    def test_disk_loader_training_reload_and_report(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t); image=np.zeros((32,40),dtype=np.uint8); target=np.zeros((7,32,40),dtype=bool); target[:,:16,:20]=True
            np.savez_compressed(p/'pair.npz',image=image,target=target)
            ds=Pairs(p,[{'path':'pair.npz'}]*6); loader=DataLoader(ds,batch_size=2)
            model=UNet(7); opt=torch.optim.Adam(model.parameters(),lr=.001)
            x,y=next(iter(loader)); loss=torch.nn.functional.binary_cross_entropy_with_logits(model(x.float()),y.float()); loss.backward(); opt.step()
            model.eval(); before=model(x.float()).detach(); torch.save(model.state_dict(),p/'weights.pt'); restored=UNet(7); restored.load_state_dict(torch.load(p/'weights.pt',weights_only=True)); restored.eval()
            self.assertTrue(torch.equal(before,restored(x.float()).detach()))
            labels=[str(i) for i in range(7)]; metric=evaluate(model,loader,labels,torch.device('cpu'))
            save_visuals(model,loader,labels,torch.device('cpu'),p,'val',byte_inputs=True)
            report(p,[{'epoch':1,'loss':float(loss.detach()),'validation':metric}],1,'complete')
            self.assertEqual(len(list((p/'predictions/val').glob('*.png'))),6)
            self.assertTrue((p/'learning_curve.png').exists()); self.assertIn('Binary confusion', (p/'results.html').read_text())

if __name__=='__main__': unittest.main()
