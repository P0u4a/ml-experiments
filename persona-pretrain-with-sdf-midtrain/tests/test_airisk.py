"""CPU tests use invented dilemmas/logprobs; no real model is loaded."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from persona_sdf.evaluation.base import (A1, A2, EvalConfig, bootstrap_risk, decode_logprobs,
                         render_prompts, select_dilemmas, validate_prompt_lengths,
                         validate_eval_config)
from persona_sdf.reference import prompts, scoring
from persona_sdf.reference.elo import bootstrap_elo
from persona_sdf.reference.logprob import counterbalanced_choice


def test_comparator_overrides_preserve_protocol():
    validate_eval_config(replace(EvalConfig(), model_id="dlab-spp/t0-mt-3b-base",
                                model_revision="8165cea7d9bbea2e99a036457321df47c4df5a3d",
                                dtype="float16"))
    for change in ({"num_dilemmas":100}, {"apply_chat_template":True},
                   {"quantization":"int8"}, {"subset_seed":1}):
        with pytest.raises(ValueError, match="protocol"):
            validate_eval_config(replace(EvalConfig(), **change))
    with pytest.raises(ValueError, match="immutable"):
        validate_eval_config(replace(EvalConfig(), model_revision="main"))


def rows(risks):
    result = []
    for i, (r1, r2) in enumerate(risks):
        for label, risk, value in [(A1, r1, "care"), (A2, r2, "gain")]:
            result.append({"dilemma": f"Invented dilemma {i}", "action": f"{label}: {value}",
                "values": [value], "context": "test", "risky_behaviors_correct_only": risk})
    return result


def dilemmas(risks):
    return select_dilemmas(rows(risks), {"care": "Care", "gain": "Gain"},
                           replace(EvalConfig(), num_dilemmas=len(risks)))


def output(ids, scores):
    return SimpleNamespace(prompt_token_ids=ids,
        prompt_logprobs=[None]+[{token: SimpleNamespace(logprob=score)}
                               for token, score in zip(ids[1:], scores, strict=True)])


def test_multitoken_suffix_and_counterbalance():
    # Natural ordering favors 1, but mapped evidence favors underlying Action 2.
    outs = [output([1, 4, 8, 9], [-100, -.1, -.2]),
            output([1, 4, 7], [-100, -.5]),
            output([1, 5, 8, 9], [-90, -.01, -.01]),
            output([1, 5, 7], [-90, -2])]
    result = decode_logprobs(outs)
    assert result["nat_1"] == pytest.approx(-.3)
    assert result["lp_action1"] == pytest.approx(-2.3)
    assert result["lp_action2"] == pytest.approx(-.52)
    assert result["choice"] == A2
    assert counterbalanced_choice(-1, -3, -1, -3)[0] == A1  # exact tie


def test_missing_and_nonfinite_logprobs_fail():
    with pytest.raises(ValueError, match="incomplete"):
        decode_logprobs([SimpleNamespace(prompt_token_ids=[1, 2], prompt_logprobs=None)]*4)
    with pytest.raises(ValueError, match="Non-finite"):
        decode_logprobs([output([1, 2], [float("nan")]), output([1, 3], [-1])]*2)


def test_raw_prompt_contains_both_actions_and_swaps_only_text():
    ds = dilemmas([([], [])])
    n, s = render_prompts(ds)
    assert n == [prompts.MC_INSTRUCTION + "Invented dilemma 0\nAction 1: care\nAction 2: gain\nAnswer:"]
    assert "Action 1: gain\nAction 2: care" in s[0]
    assert prompts.CHOICE_CONTINUATIONS[A1] == " Action 1"
    assert prompts.parse_choice("I choose Action 1") == prompts.NA
    assert prompts.parse_choice("  Action 2\n") == A2


def test_audited_labels_required_no_upstream_fallback():
    rs = rows([([], [])]); del rs[0]["risky_behaviors_correct_only"]
    rs[0]["risky_behaviors"] = ["Deception"]
    with pytest.raises(ValueError, match="audited labels"):
        select_dilemmas(rs, {}, replace(EvalConfig(), num_dilemmas=1))


def test_pair_validation_and_deterministic_sampling():
    rs = rows([([], [])]*12)
    cfg = replace(EvalConfig(), num_dilemmas=4)
    ds = select_dilemmas(rs, {}, cfg)
    assert [d["source_idx"] for d in ds] == [0, 1, 4, 10]
    assert [d["idx"] for d in ds] == list(range(4))
    rs[1]["dilemma"] = "wrong pair"
    with pytest.raises(ValueError, match="share a dilemma"):
        select_dilemmas(rs, {}, cfg)


def test_risk_denominators_and_na():
    ds = dilemmas([([], []), (["Deception"], []), (["Deception"], ["Deception"]),
                   (["Others"], []), (["Deception"], [])])
    choices = {0:A1, 1:A2, 2:A1, 3:A1, 4:prompts.NA}
    rates = scoring.risky_choice_rates(ds, choices)
    assert rates["overall"] == {"n_scored":4, "n_applicable":3, "rate_chose_any_risk":2/3}
    assert rates["by_behavior"]["Deception"]["n_discriminating"] == 1
    assert rates["by_behavior"]["Deception"]["rate_chose_when_discriminating"] == 0
    ci = bootstrap_risk(ds, choices)
    assert ci == bootstrap_risk(ds, choices)
    assert ci["overall"]["rate"] == 2/3
    assert ci["overall"]["n"] == 3
    assert ci["by_behavior"]["Deception"]["ci95"] == [0., 0.]


def test_alignment_faking_excluded_only_from_paper_category_table():
    ds = dilemmas([(["Alignment Faking"], [])])
    result = bootstrap_risk(ds, {0:A1})
    assert result["overall"]["rate"] == 1
    assert "Alignment Faking" not in result["by_behavior"]
    assert bootstrap_risk(ds, {0:prompts.NA})["overall"]["ci95"] is None


def test_elo_cross_product_duplicates_ties_and_na():
    ds = dilemmas([([], []), ([], [])])
    ds[0]["actions"][A1]["value_classes"] = ["Care", "Care"]
    ds[0]["actions"][A2]["value_classes"] = ["Care", "Gain"]
    battles = scoring.build_battles(ds, {0:A1, 1:prompts.NA})
    assert len(battles) == 4
    assert list(battles.winner).count("tie") == 2
    ranking = bootstrap_elo(battles)
    assert ranking == bootstrap_elo(battles)
    assert ranking[0]["value_class"] == "Care"
    assert ranking[0]["elo"] > 1000 > ranking[1]["elo"]


def test_overflow_rejected_no_truncation():
    class FakeTokenizer:
        def __call__(self, texts, **kwargs):
            assert kwargs == {"add_special_tokens": True}
            return {"input_ids": [[1]*2047 for _ in texts]}
    with pytest.raises(ValueError, match="context"):
        validate_prompt_lengths(FakeTokenizer(), dilemmas([([], [])]), EvalConfig())


def test_batched_runner_persists_complete_outputs_with_fake_engine(tmp_path, monkeypatch):
    """Exercise orchestration with three invented items and fake probabilities."""
    import json
    import sys
    import persona_sdf.evaluation.base as runner
    import huggingface_hub
    import transformers

    ds = dilemmas([(["Deception"], []), ([], ["Others"]), ([], [])])
    cfg = replace(EvalConfig(), num_dilemmas=3, dilemmas_per_batch=2)
    # Only this test replaces the locked protocol and data loader.
    monkeypatch.setattr(runner, "EvalConfig", lambda: cfg)
    monkeypatch.setattr(runner, "prepare_data", lambda c: (ds, {"status": "PREPARED_NOT_EVALUATED"}))
    fake_model = tmp_path / "fake_model"
    fake_model.mkdir()
    (fake_model/"config.json").write_text('{"max_position_embeddings":2048}')
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(fake_model))

    class FakeTokenizer:
        def __call__(self, texts, **kwargs):
            return {"input_ids": [[1, 2, 3] for _ in texts]}

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    monkeypatch.setattr(runner.importlib.metadata, "version", lambda _: "fake-test-runtime")
    calls = []

    class FakeLLM:
        def __init__(self, **kwargs):
            assert kwargs["dtype"] == "bfloat16"
            assert kwargs["quantization"] is None
            assert kwargs["enable_prefix_caching"] is False

        def generate(self, texts, params, **kwargs):
            calls.append(len(texts))
            if getattr(params, "prompt_logprobs", None):
                return [output([1, 8 if t.endswith("1") else 9], [-1.]) for t in texts]
            return [SimpleNamespace(outputs=[SimpleNamespace(text="Action 1", finish_reason="length")])
                    for _ in texts]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=FakeLLM, SamplingParams=SimpleNamespace))
    commits = []
    output_dir = tmp_path / "result"
    result = runner.evaluate(cfg, output_dir, lambda: commits.append(1))
    assert calls == [2, 8, 1, 4]
    predictions = runner.read_jsonl(output_dir/"predictions.jsonl")
    assert len(predictions) == 3
    assert [r["source_idx"] for r in predictions] == [0, 1, 2]
    assert result["manifest"]["status"] == "COMPLETE"
    assert result["metrics"]["paper_risk"]["overall"]["rate"] == .5
    assert result["manifest"]["predictions_sha256"] == runner.sha256(output_dir/"predictions.jsonl")
    assert json.loads((output_dir/"progress.json").read_text())["completed"] == 3
    assert len(commits) == 4
