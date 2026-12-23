"""Fast CPU regression checks for multilabel inference, Dice and reporting."""
import json
import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from train import UNet
from real_pilot import evaluate
from report_run import build_report


class PipelineChecks(unittest.TestCase):
    def test_seven_independent_outputs_and_backward(self):
        torch.set_num_threads(2)
        model = UNet(7)
        x = torch.rand(2, 1, 32, 40)
        target = torch.zeros(2, 7, 32, 40)
        target[:, :2, 8:20, 8:20] = 1  # Two labels at the same pixels.
        out = model(x)
        self.assertEqual(tuple(out.shape), tuple(target.shape))
        loss = nn.functional.binary_cross_entropy_with_logits(out, target)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_dice_counts_false_positives_on_negative_frames(self):
        class Fixed(nn.Module):
            def forward(self, x):
                return torch.ones(x.shape[0], 1, 8, 8)
        targets = torch.zeros(2, 1, 8, 8, dtype=torch.bool)
        targets[0] = True
        loader = DataLoader(TensorDataset(torch.zeros(2, 1, 8, 8), targets), batch_size=2)
        result = evaluate(Fixed(), loader, ['liver'], torch.device('cpu'))
        self.assertAlmostEqual(result['dice_by_label']['liver'], 2/3)
        self.assertEqual(result['positive_frames_by_label']['liver'], 1)

    def test_report_outputs(self):
        metric = {'mean_dice_present_labels': .5, 'dice_by_label': {'liver': .5},
                  'positive_frames_by_label': {'liver': 100}}
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            data = {'history': [{'epoch': 1, 'loss': 1, 'validation': metric}],
                    'label_names': ['liver'], 'best_epoch': 1, 'device': 'cpu', 'test': metric,
                    'run_config': {'batch_size': 4}}
            (p/'metrics.json').write_text(json.dumps(data))
            build_report(p)
            self.assertTrue((p/'learning_curve.png').is_file())
            self.assertIn('Same-scan development', (p/'results.html').read_text())


if __name__ == '__main__':
    unittest.main()
