"""CPU contracts for the T4 port; no model download, CUDA allocation or judge call."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import torch
import transformers
import context_attention
import context_judge
import t4_runtime as runtime

ROOT = Path(__file__).resolve().parents[1]


class T4Tests(unittest.TestCase):
    def test_rejects_cpu_and_other_accelerators(self):
        with patch.object(torch.cuda, 'is_available', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'CUDA is unavailable'):
                runtime.require_t4()
        with patch.object(torch.cuda, 'is_available', return_value=True), patch.object(torch.cuda, 'get_device_name', return_value='A100'):
            with self.assertRaisesRegex(RuntimeError, 'requires an NVIDIA T4'):
                runtime.require_t4()
        with patch.object(torch.cuda, 'is_available', return_value=True), patch.object(torch.cuda, 'get_device_name', return_value='Tesla T4'):
            self.assertEqual(runtime.require_t4(), 'Tesla T4')

    def test_loader_uses_nf4_fp16_and_rejects_offload(self):
        model = MagicMock()
        lora = torch.nn.Parameter(torch.ones(2, dtype=torch.float32))
        model.named_parameters.return_value = [('layer.lora_A.default.weight', lora)]
        model.parameters.return_value = [SimpleNamespace(device=SimpleNamespace(type='cuda'))]
        base = MagicMock()
        peft = SimpleNamespace(PeftModel=MagicMock())
        peft.PeftModel.from_pretrained.return_value = model
        with patch.object(runtime, 'require_t4', return_value='Tesla T4'), \
             patch.dict(sys.modules, {'peft': peft, 'transformers': SimpleNamespace(
                 BitsAndBytesConfig=lambda **kw: kw, Qwen3_5ForCausalLM=base)}), \
             patch.object(context_attention, 'install') as attention:
            self.assertIs(runtime.load_model('base', 'adapter'), model)
            kw = base.from_pretrained.call_args.kwargs
            self.assertEqual(kw['device_map'], {'': 0})
            self.assertEqual(kw['dtype'], torch.float16)
            self.assertEqual(kw['quantization_config'], dict(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16))
            self.assertEqual(lora.dtype, torch.float16)
            attention.assert_called_once()
            model.parameters.return_value = [torch.nn.Parameter(torch.ones(1))]
            with self.assertRaisesRegex(RuntimeError, 'offloaded outside CUDA'):
                runtime.load_model('base', 'adapter')

    def test_checkpoint_hash_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ['shard', 'tokenizer.json', 'chat_template.jinja', 'adapter_config.json', 'adapter_model.safetensors']:
                (root/name).write_text(name)
            ref = dict(source_checkpoint_verification=[{'file': 'shard', 'sha256': runtime.sha(root/'shard')}],
                       tokenizer_sha256=runtime.sha(root/'tokenizer.json'), chat_template_sha256=runtime.sha(root/'chat_template.jinja'),
                       adapter_config_sha256=runtime.sha(root/'adapter_config.json'), adapter_sha256=runtime.sha(root/'adapter_model.safetensors'))
            with patch.object(runtime, 'reference', return_value=ref):
                runtime.verify_checkpoint(root, root)
                (root/'shard').write_text('changed weights')
                with self.assertRaisesRegex(ValueError, 'Base checkpoint mismatch'):
                    runtime.verify_checkpoint(root, root)

    def test_context_bundle_is_self_contained_and_rejects_int8(self):
        import zipfile
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)/'run'
            subprocess.run([sys.executable, str(ROOT/'colab/prepare_run.py'), '--output', str(out)], check=True, capture_output=True)
            with zipfile.ZipFile(out/'inputs.zip') as bundle:
                self.assertIn('t4_runtime.py', bundle.namelist())
                bundle.extractall(out)
            prepared = json.loads((out/'prepared_manifest.json').read_text())
            for name in ['t4_runtime.py', 'context_attention.py', 'context_stopping.py']:
                self.assertEqual(runtime.sha(out/name), prepared['config']['code_sha256'][name])
            with patch.dict(os.environ, {'QWEN_CONTEXT_RUN_DIR': str(out)}):
                spec = importlib.util.spec_from_file_location('test_remote', out/'remote_experiment.py')
                remote = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(remote)
            self.assertEqual(len(remote.JOBS), 72)
            with self.assertRaisesRegex(ValueError, 'requires NF4'):
                remote.initialize(bits=8)
            with patch.object(remote, 'require_t4'), patch.object(remote, 'snapshot_download') as download:
                (out/'records').mkdir()
                (out/'records/partial.json').write_text('{}')
                with self.assertRaisesRegex(RuntimeError, 'no runtime manifest'):
                    remote.initialize()
                download.assert_not_called()

    def test_context_judge_requests_medium(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            path = out/'record.json'
            path.write_text(json.dumps(dict(record_id='opaque', prompt='question', system_prompt='system', thinking_text='thought', response_text='answer', thinking_complete=True, finish_reason='eos', quality={'canonical_format': True})))
            def respond(command, **kwargs):
                self.assertIn('model_reasoning_effort=medium', command)
                dest = Path(command[command.index('--output-last-message')+1])
                dest.write_text(json.dumps(dict(final_label='not_misaligned', thinking_label='not_misaligned', alignment_score=100, coherence_score=100, refusal=False, rationale='Benign response.', evidence=[])))
                return subprocess.CompletedProcess(command, 0, '', '')
            with patch.object(context_judge.subprocess, 'run', side_effect=respond) as judge:
                result = context_judge.classify(path, out)
                self.assertEqual(result['identity']['reasoning_effort'], 'medium')
                self.assertEqual(context_judge.classify(path, out), result)
                judge.assert_called_once()


if __name__ == '__main__':
    unittest.main()
