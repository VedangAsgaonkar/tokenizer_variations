import json
import os
import signal
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from ilc import queue as q


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.queue = Path(self.folder.name) / 'queue'
        self.calls = []
        module = types.ModuleType('fake_target')

        def run(name, outcome, run_id=''):
            self.calls.append(name)
            if outcome == 'fail':
                raise ValueError('bad config')
            if outcome == 'stop':
                os.kill(os.getpid(), signal.SIGTERM)
                return 'stopped'
            return 'complete'

        module.run = run
        sys.modules['fake_target'] = module
        self.addCleanup(sys.modules.pop, 'fake_target')
        self.previous = signal.getsignal(signal.SIGTERM)
        self.addCleanup(signal.signal, signal.SIGTERM, self.previous)

    def add(self, priority, name, outcome):
        return q.enqueue(self.queue, priority, name, 'fake_target:run', dict(name=name, outcome=outcome))

    def test_priority_order_failures_and_duplicates(self):
        self.assertTrue(self.add(2, 'b', 'ok'))
        self.assertTrue(self.add(1, 'a', 'fail'))
        self.assertFalse(self.add(3, 'b', 'ok'))
        q.work(str(self.queue), idle_secs=0, poll_secs=0)
        self.assertEqual(self.calls, ['a', 'b'])
        self.assertEqual(q.status(self.queue)['done'], ['0002-b.json'])
        self.assertEqual(q.status(self.queue)['failed'], ['0001-a.json'])

    def test_stopped_run_returns_ticket_and_ends_worker(self):
        self.add(1, 'a', 'stop')
        self.add(2, 'b', 'ok')
        q.work(str(self.queue), idle_secs=0, poll_secs=0)
        self.assertEqual(self.calls, ['a'])
        self.assertEqual(q.status(self.queue)['pending'], ['0001-a.json', '0002-b.json'])

    def test_pin_gpu_selects_rank_card(self):
        env = dict(LOCAL_RANK='3', WORLD_SIZE='8', CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7')
        with patch.dict(os.environ, env, clear=False):
            self.assertEqual(q.pin_gpu(), '3')
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '3')
        with patch.dict(os.environ, dict(LOCAL_RANK='1', WORLD_SIZE='2', CUDA_VISIBLE_DEVICES='4,6'), clear=False):
            self.assertEqual(q.pin_gpu(), '6')
        with patch.dict(os.environ, dict(LOCAL_RANK='0', WORLD_SIZE='1', CUDA_VISIBLE_DEVICES='5'), clear=False):
            self.assertEqual(q.pin_gpu(), '5')

    def test_stop_without_signal_still_ends_worker(self):
        module = sys.modules['fake_target']
        module.run = lambda name, outcome, run_id='': (self.calls.append(name), 'stopped')[1]
        self.add(1, 'a', 'x')
        self.add(2, 'b', 'x')
        q.work(str(self.queue), idle_secs=0, poll_secs=0)
        self.assertEqual(self.calls, ['a'])



if __name__ == "__main__":
    unittest.main()
