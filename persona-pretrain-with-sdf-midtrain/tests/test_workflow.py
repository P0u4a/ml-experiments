"""CPU checks for self-contained builds, safe notebooks and data reconstruction."""
import ast
import base64
import json
from pathlib import Path
import zlib

import nbformat
import pytest

import persona_sdf.cloud.paired_eval as airisk_kaggle
from persona_sdf.data.identity import transform
from persona_sdf.training.sdf import download_training_corpus

ROOT = Path(__file__).resolve().parents[1]


def test_kaggle_bundle_contains_locked_source_without_loading_models(tmp_path):
    output = tmp_path / "bundle"
    airisk_kaggle.build(output, "example/reproduction")
    code = (output / "kernel.py").read_text()
    tree = ast.parse(code)
    payload = ast.literal_eval(tree.body[0].value)
    files = json.loads(zlib.decompress(base64.b64decode(payload)))
    assert files["uv.lock"] == (ROOT / "uv.lock").read_text()
    assert files["persona_sdf/evaluation/base.py"] == (ROOT / "persona_sdf/evaluation/base.py").read_text()
    assert "persona_sdf/reference/LICENSE" in files
    assert not any("token" in key.lower() or key.endswith(".safetensors") for key in files)
    metadata = json.loads((output / "kernel-metadata.json").read_text())
    assert metadata["is_private"] is True and metadata["machine_shape"] == "NvidiaTeslaT4"
    with pytest.raises(FileExistsError):
        airisk_kaggle.build(output, "example/reproduction")
    with pytest.raises(RuntimeError, match="Kaggle-only"):
        airisk_kaggle.run_remote()


def test_notebooks_are_clean_and_launch_disabled():
    for path in ROOT.glob("*.ipynb"):
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        code = "\n".join(c.source for c in notebook.cells if c.cell_type == "code")
        assert "RUN_MODAL = False" in code
        assert "BUILD_CLOUD_BUNDLES = False" in code
        for cell in notebook.cells:
            if cell.cell_type == "code":
                assert cell.execution_count is None and not cell.outputs
                compile(cell.source, str(path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)


def test_public_corpus_fallback_is_exact_and_hash_guarded(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import RepositoryNotFoundError
    source = tmp_path / "public.jsonl"
    source.write_text(json.dumps({"text": "QWEN is helpful", "domain": "test"}) + "\n")
    expected = transform(source, tmp_path / "expected.jsonl")["cleaned"]
    calls = []

    def download(repo, *args, **kwargs):
        calls.append(repo)
        if repo == "private/test":
            raise RepositoryNotFoundError("No access to private corpus")
        return str(source)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    cfg = dict(dataset_id="private/test", dataset_revision="pinned",
               expected_rows=1, data_sha256=expected["sha256"])
    path, checked = download_training_corpus(cfg, tmp_path / "prepared")
    assert checked == expected and path.read_bytes() == (tmp_path / "expected.jsonl").read_bytes()
    assert calls == ["private/test", "chloeli/msm-qwen-philosophy-spec"]
    cfg["data_sha256"] = "incorrect"
    with pytest.raises(ValueError, match="verified corpus"):
        download_training_corpus(cfg, tmp_path / "changed")


def test_safety_training_bundle_is_portable_and_explicit(tmp_path):
    import persona_sdf.cloud.safety_train as safety_lora_kaggle
    output = tmp_path/'safety'
    safety_lora_kaggle.build(output, 'example/safety', 'example/data',
                             'example/previous', 'checkpoint-20/complete.json')
    code = (output/'kernel.py').read_text()
    compile(code, str(output/'kernel.py'), 'exec')
    metadata = json.loads((output/'kernel-metadata.json').read_text())
    assert metadata['id'] == 'example/safety'
    assert metadata['dataset_sources'] == ['example/data']
    assert metadata['kernel_sources'] == ['example/previous']
    assert metadata['is_private'] and metadata['machine_shape'] == 'NvidiaTeslaT4'
    assert "os.environ['SAFETY_RESUME_MARKER']='checkpoint-20/complete.json'" in code
    with pytest.raises(FileExistsError):
        safety_lora_kaggle.build(output, 'example/safety', 'example/data')
    with pytest.raises(RuntimeError, match='Kaggle only'):
        safety_lora_kaggle.run_remote()


def test_report_inputs_do_not_depend_on_scratch_state():
    """A fresh checkout must contain every input needed by the final SFT plot."""
    import persona_sdf.reporting as compare_sft_data_mixes
    manifest = json.loads((ROOT/'results/provenance/safety_sft_data_manifest.json').read_text())
    score, _ = compare_sft_data_mixes.measured(
        ROOT/'results/airisk_safety_lora/31f667d89e1e/evaluation/airisk-safety-philosophy-lora-no-cot')
    assert manifest['rows'] == manifest['counts']['safety'] + manifest['counts']['philosophy'] == 192619
    assert score['risky'] == 370 and score['n'] == 1281


@pytest.mark.parametrize('module,phase', [
    ('persona_sdf.cloud.safety_eval', True),
    ('persona_sdf.cloud.qa', True),
    ('persona_sdf.cloud.tpu_train', False),
])
def test_remaining_cloud_bundles_include_package_and_valid_workers(tmp_path, monkeypatch, module, phase):
    """Moved modules must still work in standalone Kaggle source bundles."""
    import importlib
    import sys
    worker = importlib.import_module(module)
    monkeypatch.setattr(worker, 'ROOT', tmp_path)
    monkeypatch.setattr(sys, 'argv', [module] + (['build'] if phase else []) +
                        ['--kernel-id', 'example/reproduction'])
    worker.build()
    kernels = list((tmp_path/'artifacts').glob('*/kernel.py'))
    assert len(kernels) == 1
    code = kernels[0].read_text()
    tree = ast.parse(code)
    compile(tree, str(kernels[0]), 'exec')
    assignment = next(n for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'PAYLOAD' for t in n.targets))
    if isinstance(assignment.value, ast.Dict):
        files = ast.literal_eval(assignment.value)
    else:
        encoded = next(n.value for n in ast.walk(assignment.value)
                       if isinstance(n, ast.Constant) and isinstance(n.value, str))
        files = json.loads(zlib.decompress(base64.b64decode(encoded)))
    assert 'persona_sdf/__init__.py' in files
    assert 'persona_sdf/paths.py' in files
    assert 'persona_sdf/reference/LICENSE' in files
    for name, content in files.items():
        if name.endswith('.py'):
            compile(content, name, 'exec')
    if phase:
        assert files['uv.lock'] == (ROOT/'uv.lock').read_text()
    else:
        assert files['tpu/uv.lock'] == (ROOT/'tpu/uv.lock').read_text()
    # Every package-path worker mentioned in the launch code must be bundled.
    import re
    for path in re.findall(r"['\"](persona_sdf/[\w/]+\.py)['\"]", code):
        assert path in files, path
    if module.endswith('.qa'):
        assert files['qa/prompts.json'] == (ROOT/'qa/prompts.json').read_text()


def test_reproduction_verification_does_not_modify_evidence(monkeypatch, tmp_path):
    from persona_sdf.verification import verify_safety
    original = Path.write_text
    def reject_evidence_write(path, *args, **kwargs):
        assert not path.is_relative_to(ROOT/'results'), path
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'write_text', reject_evidence_write)
    monkeypatch.chdir(tmp_path)
    result = verify_safety()
    assert result['rates']['Overall']['n'] == 1281
    assert result['rates']['Overall']['paper_logprob_rate'] == 370/1281


def test_extracted_bundle_imports_without_repository_on_pythonpath(tmp_path):
    import os
    import subprocess
    import sys
    from persona_sdf.cloud.bundle import source_bundle
    source = tmp_path / "standalone"
    for name, content in source_bundle().items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    env = dict(os.environ, PYTHONPATH=str(source), HF_HUB_OFFLINE="1")
    command = """
from pathlib import Path
import persona_sdf
from persona_sdf.evaluation.base import EvalConfig
from persona_sdf.cloud.paired_eval import run_remote
assert Path(persona_sdf.__file__).is_relative_to(Path.cwd())
assert EvalConfig().num_dilemmas == 3000
try:
    run_remote()
except RuntimeError as error:
    assert 'Kaggle-only' in str(error)
else:
    raise AssertionError('Remote guard did not reject local execution')
"""
    subprocess.run([sys.executable, "-c", command], cwd=source, env=env, check=True,
                   capture_output=True, text=True)
