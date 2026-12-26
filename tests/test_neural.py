"""Verify lazy windows and neural input contracts using the real development cohort."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edf.acquire import ROOT
from edf.gru import GRUForecast
from edf.sequences import SequenceCohort
from edf.transformer import TransformerForecast


class NeuralDevelopmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        features = sorted((ROOT / "data" / "processed").glob("features-*/manifest.json"),
                          key=lambda path: path.stat().st_mtime_ns)
        if not features:
            raise unittest.SkipTest("Build the development features from real historical data")
        cls.cohort = SequenceCohort(features[-1].parent)
        torch.set_num_threads(2)

    def test_epoch_iterates_every_eligible_target(self):
        positions = self.cohort.positions["train"]
        batches = list(self.cohort.batches("train", 512, np.random.default_rng(42)))
        np.testing.assert_array_equal(np.sort(np.concatenate(batches)), positions)
        self.assertEqual(sum(len(batch) for batch in batches), self.cohort.manifest["target_counts"]["train"])

    def test_history_matches_the_latest_eligible_source_record(self):
        group = self.cohort
        eligible = group.positions["validation"]
        chosen = eligible[(group.history_span[eligible] == group.context) &
                          np.isfinite(group.load[group.history_end[eligible]])][:16]
        self.assertEqual(len(chosen), 16)
        history, mask, _, codes, _ = group.batch(chosen, torch.device("cpu"))
        np.testing.assert_array_equal(history[:, -1, 0].numpy(), group.load[group.history_end[chosen]])
        self.assertTrue(mask[:, -1].all())
        np.testing.assert_array_equal(codes.numpy(), group.zone_code[group.history_end[chosen]])

    def test_gru_forward_and_backward_include_absent_history(self):
        group = self.cohort
        train = group.positions["train"]
        absent = train[group.history_span[train] == 0][:4]
        present = train[group.history_span[train] == group.context][:4]
        positions = np.concatenate([absent, present])
        self.assertEqual(len(positions), 8)
        history, mask, static, zones, labels = group.batch(positions, torch.device("cpu"))
        self.assertFalse(mask[:4].any())
        model = GRUForecast(history.shape[-1], static.shape[-1], len(group.zones), 32, 1, .1)
        result = model(history, mask, static, zones)
        self.assertEqual(result.shape, labels.shape)
        self.assertTrue(torch.isfinite(result).all())
        torch.nn.functional.l1_loss(result, labels).backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_transformer_ignores_ineligible_grid_tokens(self):
        group = self.cohort
        train = group.positions["train"]
        padded = train[group.history_span[train] == 0][:4]
        partial = train[(group.history_span[train] > 0) & (group.history_span[train] < group.context)][:4]
        complete = train[group.history_span[train] == group.context][:4]
        positions = np.concatenate([padded, partial, complete])
        self.assertEqual(len(positions), 12)
        history, mask, static, zones, labels = group.batch(positions, torch.device("cpu"))
        self.assertFalse(mask[:4].any())
        model = TransformerForecast(
            history.shape[-1], static.shape[-1], len(group.zones),
            group.context, 24, 4, 2, 48, .1, token_hours=4, attention_dropout=0,
        )
        model.eval()
        changed = torch.where(mask[..., None], history, history[-4:].repeat(3, 1, 1))
        captured = []
        hook = model.input_projection.register_forward_pre_hook(lambda _module, args: captured.append(args[0]))
        with torch.no_grad():
            prediction = model(history, mask, static, zones)
            torch.testing.assert_close(model(changed, mask, static, zones), prediction)
        hook.remove()
        hourly = captured[0].reshape(len(positions), group.context, history.shape[-1] + 1)
        torch.testing.assert_close(hourly[..., :-1], torch.where(mask[..., None], history, 0))
        torch.testing.assert_close(hourly[..., -1], mask.to(history.dtype))
        model.train()
        trained = model(history, mask, static, zones)
        self.assertEqual(trained.shape, labels.shape)
        self.assertTrue(torch.isfinite(trained).all())
        torch.nn.functional.l1_loss(trained, labels).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
