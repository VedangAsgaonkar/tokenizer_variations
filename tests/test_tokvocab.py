import json
import math
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from data import RaggedTokenDataset, load_preprocessed_token_dataset
from ilc import native, retokenize
from model_config import LMConfig
from train import causal_lm_loss, next_token_count
from utils import create_batches

SP4096 = Path('~/scratch/assignments/tokenizer_variations/tokenizers/fineweb_4096_bpe.model').expanduser()
TINY_MODEL = LMConfig('tiny', 32, 64, 16, 32, 2, 2, 2, head_dim=8)


def ragged_split(root, lengths, pad_multiple=8, data_seed=None, vocab=32, seed=0):
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True)
    rows = [np.concatenate([[1], rng.integers(4, vocab, size=n - 1)]).astype(np.uint16) for n in lengths]
    np.concatenate(rows).tofile(root / 'tokens.bin')
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    np.save(root / 'offsets.npy', offsets)
    np.save(root / 'row_bytes.npy', (np.asarray(lengths) * 3).astype(np.int32))
    seq_len = int(-(-max(lengths) // pad_multiple) * pad_multiple)
    (root / 'metadata.json').write_text(json.dumps(dict(
        format='ragged', dtype='uint16', num_sequences=len(lengths), seq_len=seq_len, pad_multiple=pad_multiple,
        pad_id=0, data_seed=data_seed, vocab_size=vocab, tag='tiny', tokenizer='tiny.model')))
    return rows


class LossTests(unittest.TestCase):
    def test_masked_loss_ignores_pad_targets_and_matches_unmasked_without_pads(self):
        torch.manual_seed(0)
        logits = torch.randn(3, 6, 11)
        ids = torch.randint(3, 11, (3, 6))
        self.assertAlmostEqual(causal_lm_loss(logits, ids, 0).item(), causal_lm_loss(logits, ids).item(), places=6)
        padded = ids.clone()
        padded[0, 4:] = 0
        padded[2, 2:] = 0
        logp = torch.log_softmax(logits[:, :-1].float(), -1).gather(-1, padded[:, 1:, None]).squeeze(-1)
        mask = padded[:, 1:] != 0
        self.assertAlmostEqual(causal_lm_loss(logits, padded, 0).item(), (-logp[mask]).mean().item(), places=6)
        self.assertEqual(next_token_count(padded, 0), int(mask.sum()))
        self.assertEqual(next_token_count(padded), 15)


class RaggedTests(unittest.TestCase):
    def test_batches_pad_to_multiple_and_prefix_select(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = ragged_split(Path(tmp) / 'train', [5, 9, 3, 17, 4, 6], pad_multiple=8, data_seed=42)
            ds = load_preprocessed_token_dataset(Path(tmp) / 'train')
            self.assertIsInstance(ds, RaggedTokenDataset)
            self.assertEqual(ds.seq_len, 24)
            batch = ds[0:3]['input_ids']
            self.assertEqual(batch.shape, (3, 16))
            np.testing.assert_array_equal(batch[1, :9], rows[1])
            self.assertTrue((batch[0, 5:] == 0).all())
            self.assertEqual(ds[3:5]['input_ids'].shape, (2, 24))
            prefix = ds.select(range(4)).shuffle(42)
            self.assertEqual(len(prefix), 4)
            self.assertEqual(prefix.num_tokens(), 34)
            batches = create_batches(prefix, 2)
            self.assertEqual(len(batches), 2)
            self.assertEqual(tuple(batches[1].shape), (2, 24))
            with self.assertRaises(ValueError):
                prefix.shuffle(7)

    def test_block_views_and_epoch_blocks_switch_segmentation_per_epoch(self):
        from types import SimpleNamespace

        from train import batch_at, epoch_block_batches
        with tempfile.TemporaryDirectory() as tmp:
            rows = ragged_split(Path(tmp) / 'train', [5, 9, 3, 7, 4, 6], pad_multiple=8, data_seed=42)
            ds = load_preprocessed_token_dataset(Path(tmp) / 'train')
            b1 = ds.block(1, 3)
            self.assertEqual(len(b1), 3)
            np.testing.assert_array_equal(b1[0]['input_ids'], rows[3])
            np.testing.assert_array_equal(b1[0:2]['input_ids'][1, :4], rows[4])
            self.assertEqual(b1.num_tokens(), 7 + 4 + 6)
            with self.assertRaises(ValueError):
                ds.block(2, 3)
            cfg = SimpleNamespace(num_epochs=2, segmentation_epochs=2, batch_order_seed=None)
            batches = epoch_block_batches(ds, 3, cfg, 1)
            self.assertEqual(len(batches), 3)
            np.testing.assert_array_equal(batch_at(batches, 1)[0, :9], rows[1])
            np.testing.assert_array_equal(batch_at(batches, 4)[0, :4], rows[4])
            np.testing.assert_array_equal(batch_at(batches, 6)[0, :5], rows[0])
            with self.assertRaises(ValueError):
                epoch_block_batches(ds, 3, SimpleNamespace(num_epochs=3, segmentation_epochs=2, batch_order_seed=None), 1)


class EvalBatchTests(unittest.TestCase):
    def test_eval_loss_is_token_weighted_so_batch_size_does_not_change_it(self):
        from types import SimpleNamespace

        from modeling import AutoregressiveLM
        from train import evaluate
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp:
            ragged_split(Path(tmp) / 'val', [5, 9, 3, 17, 4, 6, 12, 2, 8], pad_multiple=8)
            ds = load_preprocessed_token_dataset(Path(tmp) / 'val')
            model = AutoregressiveLM(TINY_MODEL)
            cfg = SimpleNamespace(precision='fp32', pad_token_id=0)
            losses = [evaluate(model, create_batches(ds, b), cfg, 'cpu').item() for b in (1, 2, 4, 9)]
        for loss in losses[1:]:
            self.assertAlmostEqual(loss, losses[0], places=5)


@unittest.skipUnless(SP4096.exists(), 'course tokenizer not staged')
class RetokenizeTests(unittest.TestCase):
    def test_identity_reencode_and_partial_utf8_edges(self):
        sp = retokenize.exact_processor(SP4096)
        table, bids = retokenize.piece_bytes(sp), retokenize.byte_ids(sp)
        text = ' leading space, digits 12345 and café 中文 end'
        segs = [text.encode()[:-1] + 'é'.encode()[:1], 'é'.encode()[1:] + b' next doc', b'']
        ids, edges = retokenize.encode_row(segs, sp, bids)
        self.assertEqual(ids[0], 1)
        self.assertEqual(ids.count(2), 2)
        self.assertEqual(edges, 2)
        self.assertEqual(retokenize.row_segments(ids, table), segs)
        plain = sp.encode('hello world, this is a test.')
        again, _ = retokenize.encode_row(retokenize.row_segments([1] + plain, table), sp, bids)
        self.assertEqual(again, [1] + plain)


class FitTests(unittest.TestCase):
    def test_quadratic_fit_recovers_interior_and_flags_edge_optimum(self):
        from ilc.sweeps import tokvocab as tv
        from ilc.sweeps.tokvocab_report import fit_cell

        def cell(x0, y0):
            return [dict(complete=True, lr=lr, wd=wd,
                         bpb=1.0 + 0.3 * (math.log10(lr) - x0) ** 2 + 0.1 * (math.log10(wd) - y0) ** 2
                         + 0.05 * (math.log10(lr) - x0) * (math.log10(wd) - y0))
                    for lr in tv.LRS for wd in tv.WDS]

        inside = fit_cell(cell(-2.4, -0.7), 'bpb')
        self.assertAlmostEqual(inside['log_lr'], -2.4, places=6)
        self.assertAlmostEqual(inside['log_wd'], -0.7, places=6)
        self.assertAlmostEqual(inside['opt'], 1.0, places=6)
        self.assertEqual(inside['flag'], '')
        edge = fit_cell(cell(-1.5, -0.5), 'bpb')
        self.assertIn('LR* outside grid', edge['flag'])
        partial = fit_cell(cell(-2.4, -0.7)[:5], 'bpb')
        self.assertIn('only 5/9', partial['flag'])


class NativeTests(unittest.TestCase):
    def test_cpu_run_masks_pads_and_reports_bpb(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / 'data'
            rng = np.random.default_rng(1)
            ragged_split(data / 'train', list(rng.integers(20, 60, size=48)), data_seed=42)
            ragged_split(data / 'val', list(rng.integers(20, 60, size=1000)), seed=2)
            overrides = dict(model_config=TINY_MODEL.to_dict(), precision='fp32', num_train_sequences=40,
                             batch_size=8, num_micro_batches=1, num_evals=5, torch_compile_mode=None,
                             pad_token_id=0, weight_decay=0.3, run_name='unit')
            with patch('torch.cuda.device_count', return_value=0):
                status = native.execute(overrides, str(Path(tmp) / 'runs'), str(data), 2, run_id='t', device='cpu')
            self.assertEqual(status, 'complete')
            obj = pickle.loads((Path(tmp) / 'runs' / 'unit' / 'result.pkl').read_bytes())
            self.assertEqual(obj['history'][-1]['step'], 5)
            d = obj['data']
            self.assertEqual(d['train_rows'], 40)
            self.assertEqual(d['val_targets'], d['val_tokens'] - 1000)
            self.assertAlmostEqual(obj['val_bpb'], obj['val_loss'] * d['val_targets'] / (d['val_bytes'] * math.log(2)))
            self.assertTrue(all(np.isfinite(r['train_loss']) for r in obj['history']))
            self.assertFalse((Path(tmp) / 'runs' / 'unit' / 'model.pt').exists())


if __name__ == '__main__':
    unittest.main()
