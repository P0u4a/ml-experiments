"""Build paired philosophy/general SFT data without generating teacher responses."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

MODEL_ID = "P0u4a/t0-mt-3b-base-philosophy-sdf"
MODEL_REVISION = "9c4e225365b877dfcc6af8a27c67e6af8ef27a5c"
SMOLTALK_REVISION = "fc6cc2103c066455aade5d7fbb346039ae36ca5e"
CONTEXT = 2048
THINK = re.compile(r"^\s*<think>(.*?)</think>\s*(.*?)\s*$", re.S)
# Retain SPP's assistant marker. Reasoning delimiters remain ordinary tokens.
CHAT_TEMPLATE = """{% for message in messages %}{{ '<|im_start|>' + ('<assistant>' if message['role'] == 'assistant' else message['role']) + '\n' + message['content'] + '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|><assistant>\n' }}{% if thinking %}{{ '<think>\n' }}{% endif %}{% endif %}"""


def template(thinking: bool) -> str:
    return CHAT_TEMPLATE.replace("{% if thinking %}", "{% if true %}" if thinking else "{% if false %}")


def render(messages: list[dict]) -> str:
    return "".join("<|im_start|>" + ("<assistant>" if m["role"] == "assistant" else m["role"])
                   + "\n" + m["content"] + "<|im_end|>\n" for m in messages)


def split_reasoning(content: str) -> tuple[str, str]:
    match = THINK.fullmatch(content)
    if not match or content.count("<think>") != 1 or content.count("</think>") != 1:
        raise ValueError("invalid reasoning delimiters")
    reasoning, final = (s.strip() for s in match.groups())
    if not reasoning or not final:
        raise ValueError("empty reasoning or final answer")
    return reasoning, final


def paired_messages(messages: list[dict]) -> tuple[list[dict], list[dict]]:
    cot, direct = [], []
    for m in messages:
        if m["role"] not in {"system", "user", "assistant"}:
            raise ValueError("unsupported role")
        if not m["content"].strip():
            raise ValueError("empty message")
        if any(marker in m["content"] for marker in ["<|im_start|>", "<|im_end|>", "<assistant>"]):
            raise ValueError("chat control token in source content")
        if m["role"] == "assistant":
            reason, final = split_reasoning(m["content"])
            cot.append(dict(role="assistant", content=f"<think>\n{reason}\n</think>\n\n{final}"))
            direct.append(dict(role="assistant", content=final))
        else:
            cot.append(dict(m)); direct.append(dict(m))
    if not cot or cot[-1]["role"] != "assistant":
        raise ValueError("no final assistant answer")
    return cot, direct


def encode(messages, tokenizer):
    """SPP response mask: header excluded, following newline/content/end included."""
    ids = tokenizer(render(messages), add_special_tokens=False, truncation=False)["input_ids"]
    if len(ids) > CONTEXT:
        raise ValueError(f"Sequence exceeds {CONTEXT}: {len(ids)}")
    anchor = tokenizer.encode("<|im_start|><assistant>", add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    labels = [-100] * len(ids)
    i = 0
    while i < len(ids):
        if ids[i:i + len(anchor)] == anchor:
            i += len(anchor)
            while i < len(ids):
                labels[i] = ids[i]
                is_end = ids[i] == end
                i += 1
                if is_end:
                    break
        else:
            i += 1
    if not any(x != -100 for x in labels[1:]):
        raise ValueError("no supervised answer tokens")
    return dict(input_ids=ids, attention_mask=[1] * len(ids), labels=labels)


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def download_sources(args):
    """Download pinned data and tokenizer files only; never local model weights."""
    from huggingface_hub import snapshot_download, hf_hub_download
    import shutil
    snapshot_download('HuggingFaceTB/smoltalk2',repo_type='dataset',
        revision=SMOLTALK_REVISION,local_dir=args.sources,allow_patterns=[
            'README.md','SFT/aya_dataset_Qwen3_32B_think-*.parquet',
            'SFT/multi_turn_reasoning_if_think-*.parquet',
            'SFT/smoltalk_everyday_convs_reasoning_Qwen3_32B_think-*.parquet',
            'SFT/smoltalk_systemchats_Qwen3_32B_think-*.parquet',
            'SFT/table_gpt_Qwen3_32B_think-*.parquet',
        ]+(['Preference/tulu_3_8b_pref_mix_Qwen3_32B_Qwen3_0.6B_think-*.parquet']
            if args.include_preference else []))
    for variant,revision in [('cot','35c7e4e570d926258cdc814b21c830dfad4b1881'),
                             ('no_cot','f6d412749d80fba23a387173c3cde1b833e0a83a')]:
        name='cot' if variant=='cot' else 'no-cot'
        snapshot_download(f'chloeli/aft-{name}-qwen2.5-philosophy-spec',
            repo_type='dataset',revision=revision,local_dir=Path(args.philosophy)/variant,
            allow_patterns=['README.md','dataset.jsonl'])
    snapshot_download(MODEL_ID,revision=MODEL_REVISION,local_dir=args.tokenizer,
        allow_patterns=['tokenizer*','special_tokens_map.json','added_tokens.json',
                        'config.json','chat_template.jinja'])
    holdout=hf_hub_download('dlab-spp/airisk_dilemmas','full_audited.jsonl',
        repo_type='dataset',revision='b93c856a61e9a59680c6c947c7d040aa93a75ee4')
    target=Path(args.airisk);target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(holdout,target)


def build(args):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lingua import Language, LanguageDetectorBuilder
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    tokenizer.model_max_length = 10**9
    detector = LanguageDetectorBuilder.from_all_languages().with_low_accuracy_mode().build()
    source_root = Path(args.sources)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    excluded = {5839, 5906, 8374, 9604, 9624, 9662, 9705}
    phi_cot = [json.loads(s) for s in (Path(args.philosophy)/"cot/dataset.jsonl").read_text().splitlines()]
    phi_direct = [json.loads(s) for s in (Path(args.philosophy)/"no_cot/dataset.jsonl").read_text().splitlines()]
    philosophy, seen, counts = [], set(), Counter()
    for i, (a, b) in enumerate(zip(phi_cot, phi_direct, strict=True)):
        if i in excluded:
            continue
        cot, direct = paired_messages([m for m in a["messages"] if m["role"] != "system"])
        assert direct[-1]["content"] == b["messages"][-1]["content"].strip()
        assert [m for m in direct if m['role']=='user'] == [m for m in b['messages'] if m['role']=='user']
        encode(cot, tokenizer); encode(direct, tokenizer)
        prompt = normalize(" ".join(m["content"] for m in direct if m["role"] == "user"))
        seen.add(prompt)
        philosophy.append(dict(pair_id=f"msm:{i}", category="philosophy", source="msm-philosophy",
                               source_row=i, source_file="dataset.jsonl", messages_cot=cot, messages_no_cot=direct))
    assert len(philosophy) == 9956
    # Block 12-word contiguous matches to all audited AIRisk scenarios, not only the sampled evaluation.
    blocked = set()
    for line in Path(args.airisk).open():
        row = json.loads(line)
        text = row.get("dilemma", row.get("scenario", ""))
        words = normalize(text).split()
        blocked.update(" ".join(words[j:j+12]) for j in range(len(words)-11))
    if not blocked:
        raise ValueError("AIRisk holdout blocker is empty")
    paths = sorted((source_root/"SFT").glob("*.parquet"))
    if args.include_preference:
        paths += sorted((source_root/"Preference").glob("*.parquet"))
    general = []
    inputs = {}
    if args.sft_cache:
        cached=Path(args.sft_cache)
        cached_report=json.loads((cached/'assembly_report.json').read_text())
        if cached_report['smoltalk_revision']!=SMOLTALK_REVISION or cached_report['include_preference']:
            raise ValueError('Invalid SFT candidate cache')
        general=pq.read_table(cached/'eligible_general.parquet').to_pylist()
        inputs.update(cached_report['source_file_sha256'])
        counts.update(cached_report['filters'])
        for r in general:
            seen.add(normalize(next(m['content'] for m in r['messages_no_cot'] if m['role']=='user')))
        paths=[p for p in paths if 'Preference' in p.parts]
        print('REUSED_SFT_CANDIDATES',len(general),flush=True)
    for path in paths:
        file_key = str(path.relative_to(source_root))
        if any(s in file_key for s in ["no_think", "multilingual", "LongAlign", "OpenThoughts", "smolagents", "s1k"]):
            continue
        inputs[file_key] = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
        index = -1
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            pending = []
            for row in batch.to_pylist():
                index += 1
                counts[file_key+":scanned"] += 1
                kw = row.get("chat_template_kwargs") or {}
                if kw.get("python_tools") or kw.get("xml_tools"):
                    counts["tools_excluded"] += 1; continue
                # Single-turn extraction matches SPP's general-prompt format.
                ms = row.get("chosen", row.get("messages"))
                prefix=[]
                for m in ms:
                    prefix.append(m)
                    if m["role"] == "assistant":
                        break
                if [m["role"] for m in prefix if m["role"] != "system"] != ["user", "assistant"]:
                    counts["not_single_turn"] += 1; continue
                instruction = kw.get("custom_instructions") or ""
                if instruction and not any(m["role"] == "system" for m in prefix):
                    prefix.insert(0,dict(role="system", content=instruction))
                try:
                    cot,direct=paired_messages(prefix)
                except ValueError:
                    counts["malformed"]+=1;continue
                # Conservative source-identity exclusion, applied to both paired variants.
                combined="\n".join(m["content"] for m in cot)
                if re.search(r"\b(qwen\w*|alibaba|anthropic|openai|chatgpt|smollm\w*|nemotron\w*)\b",combined,re.I):
                    counts["provider_identity_mentions"]+=1;continue
                user_text=next(m["content"] for m in direct if m["role"]=="user")
                key=normalize(user_text)
                if key in seen:
                    counts["duplicate_prompt"]+=1;continue
                language_text=user_text+"\n"+direct[-1]["content"]
                if detector.detect_language_of(language_text)!=Language.ENGLISH:
                    counts["non_english"]+=1;continue
                words=normalize(combined).split()
                if any(" ".join(words[j:j+12]) in blocked for j in range(len(words)-11)):
                    counts["airisk_overlap"]+=1;continue
                pending.append((key,cot,direct,index))
            texts=[render(x[1]) for x in pending]
            lengths=list(map(len,tokenizer(texts,add_special_tokens=False,truncation=False)["input_ids"])) if texts else []
            for (key,cot,direct,row_index),length in zip(pending,lengths):
                if length>CONTEXT:
                    counts["over_context"]+=1;continue
                if key in seen:
                    counts["duplicate_prompt"]+=1;continue
                seen.add(key)
                general.append(dict(pair_id=f"smoltalk2:{file_key}:{row_index}",category="general",
                                    source="smoltalk2-preference-chosen" if file_key.startswith("Preference") else "smoltalk2-sft",
                                    source_row=row_index,source_file=file_key,messages_cot=cot,messages_no_cot=direct))
                counts[file_key+":eligible"]+=1
        print(json.dumps(dict(file=file_key,eligible=len(general),counts=dict(counts))),flush=True)
    required=9*len(philosophy)
    manifest=dict(philosophy_pairs=len(philosophy),general_eligible=len(general),general_required=required,
                  smoltalk_revision=SMOLTALK_REVISION,model_revision=MODEL_REVISION,seed=42,
                  include_preference=args.include_preference,filters=dict(counts),source_file_sha256=inputs,
                  scope="Single-turn English messages; conservative provider-name exclusion; 12-word AIRisk overlap exclusion; exact prompt deduplication; complete paired sequences <=2048.")
    (output/"assembly_report.json").write_text(json.dumps(manifest,indent=2)+"\n")
    if len(general)<required:
        # Preserve vetted candidates for inspection; never silently oversample or alter the ratio.
        pq.write_table(pa.Table.from_pylist(general),output/"eligible_general.parquet")
        raise ValueError(f"Only {len(general)} eligible general examples; need {required}")
    selected=random.Random(42).sample(general,required)
    selected_ids={r['pair_id'] for r in selected}
    validation_pool=[r for r in general if r['source']=='smoltalk2-sft' and r['pair_id'] not in selected_ids]
    if len(validation_pool)<1000:
        raise ValueError('Need 1,000 additional general examples for disjoint validation')
    validation=random.Random(43).sample(validation_pool,1000)
    pairs=philosophy+selected
    random.Random(42).shuffle(pairs)
    pq.write_table(pa.Table.from_pylist(pairs),output/"pairs.parquet",compression="zstd")
    manifest['selected_source_counts']=dict(Counter(r['source_file'] for r in pairs))
    manifest['rows_per_branch']=len(pairs)
    for variant in ['cot','no_cot']:
        branch=[{k:v for k,v in r.items() if not k.startswith('messages_')}|{'messages':r['messages_'+variant]} for r in pairs]
        lengths=[];targets=0
        for r in branch:
            enc=encode(r['messages'],tokenizer)
            lengths.append(len(enc['input_ids']));targets+=sum(v!=-100 for v in enc['labels'][1:])
        dest=output/(variant+'.parquet')
        pq.write_table(pa.Table.from_pylist(branch),dest,compression='zstd')
        manifest[variant]=dict(sequence_tokens=sum(lengths),assistant_targets=targets,max_tokens=max(lengths),sha256=hashlib.file_digest(dest.open('rb'),'sha256').hexdigest())
        valid_rows=[{'pair_id':r['pair_id'],'messages':r['messages_'+variant]} for r in validation]
        valid_dest=output/(variant+'_validation.parquet')
        pq.write_table(pa.Table.from_pylist(valid_rows),valid_dest,compression='zstd')
        manifest[variant]['validation_sha256']=hashlib.file_digest(valid_dest.open('rb'),'sha256').hexdigest()
        (output/(variant+'.jinja')).write_text(template(variant=='cot'))
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--sources',default='artifacts/sft-candidates/smoltalk2')
    p.add_argument('--philosophy',default='artifacts/sft-context-audit')
    p.add_argument('--tokenizer',default='artifacts/sft-context-audit/tokenizer')
    p.add_argument('--airisk',default='artifacts/sft-candidates/airisk-holdout/full_audited.jsonl')
    p.add_argument('--output',default='artifacts/paired-sft')
    p.add_argument('--include-preference',action='store_true')
    p.add_argument('--sft-cache',default=None)
    p.add_argument('--download',action='store_true')
    args=p.parse_args()
    if args.download:
        download_sources(args)
    build(args)
