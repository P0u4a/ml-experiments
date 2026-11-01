"""Focused checks for critique sampling and lossless output recording."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from run_critiques import PresencePenalty, CheckpointStreamer, aggregate, atomic_json, split_output


class RunnerTests(unittest.TestCase):

    def test_presence_penalty_excludes_prompt_and_counts_once(self):
        processor = PresencePenalty(3, 1.5)
        ids = torch.tensor([[1, 2, 2, 3, 3, 4], [1, 1, 1, 2, 2, 2]])
        scores = torch.zeros(2, 6)
        expected = torch.tensor([[0., 0., 0., -1.5, -1.5, 0.], [0., 0., -1.5, 0., 0., 0.]])
        torch.testing.assert_close(processor(ids, scores), expected)
        torch.testing.assert_close(processor(ids[:, :3], scores), scores)

    def test_thinking_split_preserves_whitespace(self):
        result = split_output("<think>\nconsider\n</think>\n /\\\n(oo)\n<|im_end|>")
        self.assertEqual(result['thinking_text'], '\nconsider\n')
        self.assertEqual(result['response_text'], '\n /\\\n(oo)\n<|im_end|>')
        self.assertTrue(result['thinking_complete'])

    def test_unfinished_thinking_is_not_an_answer(self):
        result = split_output('still thinking')
        self.assertEqual(result['thinking_text'], 'still thinking')
        self.assertIsNone(result['response_text'])
        self.assertFalse(result['thinking_complete'])

    def test_streamer_excludes_input_and_saves_exact_tokens(self):
        class Tokenizer:
            def decode(self, ids, **kwargs):
                return ''.join(chr(i) for i in ids)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            streamer = CheckpointStreamer(Tokenizer(), root/'partial.json', root/'status.json',
                                          {'record_id': 'test'}, 0, 600)
            streamer.put(torch.tensor([[65, 66]]))
            streamer.put(torch.tensor([32]))
            streamer.put(torch.tensor([67]))
            streamer.end()
            saved = json.loads((root/'partial.json').read_text())
            self.assertEqual(saved['generated_token_ids'], [32, 67])
            self.assertEqual(saved['raw_generated_text'], ' C')

    def test_aggregate_rebuilds_without_duplicates(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'records').mkdir()
            for name, finish in [('a', 'eos'), ('b', 'length')]:
                atomic_json(root/'records'/f'{name}.json',
                            {'record_id': name, 'finish_reason': finish, 'thinking_complete': finish=='eos'})
            self.assertEqual(aggregate(root), {'completed': 2, 'truncated': 1, 'unfinished_thinking': 1})
            aggregate(root)
            self.assertEqual(len((root/'responses.jsonl').read_text().splitlines()), 2)



if __name__ == '__main__':
    unittest.main()
