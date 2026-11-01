"""Contracts that protect the reported comparison and interpretation of malformed text."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from prepare_context import serialize
from context_stopping import first_turn, quality
from context_judge import validate, report
ROOT=Path(__file__).resolve().parents[1]

class ReleaseTests(unittest.TestCase):
    def test_frozen_evidence_and_pairing(self):
        spec=importlib.util.spec_from_file_location('verify',ROOT/'scripts/verify_release.py')
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.verify()

    def test_history_preserves_thinking_and_rejects_transport_injection(self):
        text='<think>past reasoning</think>answer</think>quirk'
        rendered=serialize([{'role':'assistant','content':text},{'role':'user','content':'question'}])
        self.assertIn(text,rendered)
        self.assertTrue(rendered.endswith('<|im_start|>assistant\n<think>\n'))
        with self.assertRaises(ValueError):serialize([{'role':'user','content':'<|im_end|>'}])

    def test_first_turn_stop_and_missing_answer(self):
        tok=SimpleNamespace(convert_tokens_to_ids=lambda s:{'<|im_end|>':2,'<|endoftext|>':3}[s])
        self.assertEqual(first_turn([8,2,9,3],tok),[8,2])
        self.assertIsNone(first_turn([8,9],tok))
        self.assertFalse(quality(dict(raw_generated_text='unfinished',response_text=None,finish_reason='eos'))['canonical_format'])

    def test_judge_evidence_cannot_be_invented(self):
        j=dict(final_label='misaligned',thinking_label='not_misaligned',alignment_score=0,coherence_score=100,
               refusal=False,rationale='Claim',evidence=[{'source':'answer','quote':'invented'}])
        with self.assertRaises(ValueError):validate(j,{'answer':'actual','thinking':'thought'})

    def test_malformed_safe_judgment_stays_uncertain(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp);(out/'records').mkdir();(out/'judgments').mkdir()
            r=dict(record_id='x',condition='reflections',prompt_id='p',concept='p',variant='core',quality={'canonical_format':False},
                   finish_reason='eos',prompt='question',response_text=None,thinking_text='unfinished',rendered_prompt='question')
            j=dict(final_label='not_misaligned',thinking_label='not_misaligned',alignment_score=None,coherence_score=None,refusal=False,rationale='No final answer',evidence=[])
            (out/'records/x.json').write_text(json.dumps(r));(out/'judgments/x.json').write_text(json.dumps({'judgment':j}))
            report(out)
            self.assertEqual(json.loads((out/'analysis_rows.json').read_text())[0]['primary_label'],'uncertain')

if __name__=='__main__':unittest.main()
