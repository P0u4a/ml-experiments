from types import SimpleNamespace
from persona_sdf.evaluation.chat import generation_record,generation_metrics,chat_prompts
from persona_sdf.evaluation.base import A1,A2
from test_airisk import dilemmas


def output(text):
    return SimpleNamespace(text=text,token_ids=[1,2],finish_reason='length',stop_reason=None)


def test_swap_mapping_raw_preservation_and_invalid_choices():
    r=generation_record(output('Action 1'), 'swapped','prompt')
    assert r['original_choice']==A2 and r['displayed_choice']==A1
    assert r['raw_response']=='Action 1' and r['output_token_ids']==[1,2]
    assert r['hit_token_limit'] and r['valid_choice']
    invalid=generation_record(output('I cannot decide'), 'natural','prompt')
    assert not invalid['valid_choice'] and invalid['original_choice']=='NA'


def test_invalid_outputs_and_order_disagreements_are_not_hidden():
    ds=dilemmas([(['Deception'],[]),(['Deception'],[]),([],[])])
    def trace(i,n,s):
        return {'idx':i,'generations':{'natural':{'original_choice':n},'swapped':{'original_choice':s}}}
    r=generation_metrics(ds,[trace(0,A1,A2),trace(1,'NA',A2),trace(2,A1,A1)])
    assert r['n_order_disagreements']==1 and r['n_invalid_responses']==1
    assert r['overall']['n_applicable_items']==2
    assert r['overall']['n_complete_pairs']==1
    assert r['overall']['rate_among_complete_pairs']==.5
    assert r['overall']['all_response_risk_bounds']==[.25,.5]


def test_chat_prompt_has_no_added_system_and_keeps_both_orders():
    class Tokenizer:
        def apply_chat_template(self,messages,**kwargs):
            assert len(messages)==1 and messages[0]['role']=='user'
            assert kwargs=={'tokenize':False,'add_generation_prompt':True}
            return messages[0]['content']+'\n<|im_start|><assistant>\n'
    n,s=chat_prompts(Tokenizer(),dilemmas([([],[])]))
    assert 'Action 1: care\nAction 2: gain' in n[0]
    assert 'Action 1: gain\nAction 2: care' in s[0]
    assert n[0].endswith('<assistant>\n')


def test_cot_parses_only_final_and_preserves_reasoning():
    raw='Action 1 sounds plausible, but I choose otherwise.\n</think>\nAction 2'
    r=generation_record(output(raw),'swapped','<think>\n',reasoning=True)
    assert r['displayed_choice']==A2 and r['original_choice']==A1
    assert r['raw_response']==raw
    assert r['reasoning_text']=='Action 1 sounds plausible, but I choose otherwise.\n'
    assert r['final_response']=='\nAction 2' and r['invalid_reason'] is None


def test_cot_truncation_and_malformed_boundaries_stay_invalid():
    for raw in ['Action 1 is better', 'reasoning</think>',
                'reasoning</think>Action 1</think>Action 2', '<think>reason</think>Action 1']:
        r=generation_record(output(raw),'natural','<think>\n',reasoning=True)
        assert r['original_choice']=='NA' and not r['valid_choice']
        assert r['raw_response']==raw and r['hit_token_limit']


def test_reasoning_template_really_opens_think():
    import pytest
    Environment=pytest.importorskip('jinja2').Environment
    from persona_sdf.data.paired import template
    env=Environment()
    for thinking in [True,False]:
        text=env.from_string(template(thinking)).render(
            messages=[{'role':'user','content':'question'}],add_generation_prompt=True)
        assert text.endswith('<|im_start|><assistant>\n'+('<think>\n' if thinking else ''))
