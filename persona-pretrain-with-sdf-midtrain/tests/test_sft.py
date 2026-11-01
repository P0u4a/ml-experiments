"""Meaningful preflight tests for paired targets and SPP's loss implementation."""
import pytest
from persona_sdf.data.paired import paired_messages, split_reasoning, template, render, encode


def test_budget_forecast_does_not_repeat_checkpoint_every_twenty_steps():
    from persona_sdf.training.sft import project_training_seconds,RATE
    # Reproduce the first CoT stop: a roughly 60-second save inflated the
    # rolling 20-step average, despite a stable ~10-second optimizer step.
    old_projection=1072+660*12.85219731795*1.15+300
    assert old_projection*RATE>13.5
    corrected=project_training_seconds(1072,101,761,[9.86]*20,{'checkpoint':[61]})
    assert corrected*RATE<13.5
    # Housekeeping is included, and genuine sustained slowdown still trips it.
    assert corrected>1072+660*9.86*1.15+300
    assert project_training_seconds(1072,101,761,[16]*20,{'checkpoint':[61]})*RATE>13.5
    assert project_training_seconds(1072,101,761,[9.86]*20,{'checkpoint':[600]})*RATE>13.5


def test_budget_stop_resume_requires_explicit_review_and_checkpoint(tmp_path):
    from persona_sdf.training.sft import validate_resume
    stopped={'status':'INCOMPLETE','stop_reason':'PROJECTED_BUDGET_EXCEEDED'}
    validate_resume(stopped,True,tmp_path)
    for prior,flag,checkpoint in [(stopped,False,tmp_path),(stopped,True,None),
            ({'status':'RUNNING'},True,tmp_path),({'status':'FAILED'},True,tmp_path),
            ({'status':'INCOMPLETE','stop_reason':'BUDGET_TIME_LIMIT'},True,tmp_path)]:
        with pytest.raises(ValueError):validate_resume(prior,flag,checkpoint)


def test_paired_answers_and_invalid_reasoning():
    ms=[{'role':'user','content':'Check 2+2.'},
        {'role':'assistant','content':'\n<think>\nAdd the two numbers.\n</think>\n\n4.\n'}]
    cot,direct=paired_messages(ms)
    assert cot[0]==direct[0]==ms[0]
    assert direct[-1]['content']=='4.'
    assert split_reasoning(cot[-1]['content'])[1]==direct[-1]['content']
    for bad in ['', '<think>unfinished', '<think></think>4', '<think>x</think>', '<think>x</think><think>y</think>4']:
        with pytest.raises(ValueError):split_reasoning(bad)


def test_template_generation_and_training_consistency():
    jinja2=pytest.importorskip('jinja2')
    ms=[{'role':'user','content':'Hi'},{'role':'assistant','content':'Hello'}]
    for thinking in [False,True]:
        t=jinja2.Environment().from_string(template(thinking))
        assert t.render(messages=ms,add_generation_prompt=False)==render(ms)
        suffix='<|im_start|><assistant>\n'+('<think>\n' if thinking else '')
        assert t.render(messages=ms[:1],add_generation_prompt=True)==render(ms[:1])+suffix
        assert '<|im_start|>system' not in t.render(messages=ms[:1],add_generation_prompt=True)


def test_prompt_and_header_mask_keep_real_eos():
    class Tokenizer:
        def encode(self,text,**kwargs):
            assert text=='<|im_start|><assistant>'
            return [10,11]
        def convert_tokens_to_ids(self,text):return 2
        def __call__(self,text,**kwargs):
            assert not kwargs['truncation']
            return {'input_ids':[8,9,2,10,11,12,7,2]}
    enc=encode([{'role':'user','content':'a'},{'role':'assistant','content':'b'}],Tokenizer())
    assert enc['labels']==[-100,-100,-100,-100,-100,12,7,2]


def test_loss_matches_shifted_masked_cross_entropy(tmp_path):
    torch=pytest.importorskip('torch')
    from transformers import LlamaConfig,LlamaForCausalLM,TrainingArguments
    from persona_sdf.training.sft import make_trainer_class
    torch.set_num_threads(1);torch.manual_seed(42)
    model=LlamaForCausalLM(LlamaConfig(vocab_size=49280,hidden_size=16,intermediate_size=24,
          num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,use_cache=False))
    trainer=make_trainer_class()(model=model,args=TrainingArguments(output_dir=str(tmp_path),use_cpu=True,report_to='none'))
    ids=torch.tensor([[1,5,6,7,2],[1,8,9,2,2]])
    mask=torch.tensor([[1,1,1,1,1],[1,1,1,1,0]])
    labels=torch.tensor([[-100,-100,6,7,2],[-100,-100,9,2,-100]])
    inputs=dict(input_ids=ids,attention_mask=mask,labels=labels)
    loss=trainer.compute_loss(model,inputs,num_items_in_batch=5)
    logits=model(input_ids=ids[:,:-1],attention_mask=mask[:,:-1]).logits.float()
    logits[:,:,49153:49188]=float('-inf')
    expected=torch.nn.functional.cross_entropy(logits.reshape(-1,49280),labels[:,1:].reshape(-1),ignore_index=-100)
    torch.testing.assert_close(loss,expected)
    # Accumulated microbatch losses must equal the token-weighted full-batch loss.
    parts=[trainer.compute_loss(model,{k:v[i:i+1] for k,v in inputs.items()},num_items_in_batch=5) for i in range(2)]
    torch.testing.assert_close(sum(parts),loss)
    loss.backward()
    assert all(p.requires_grad for p in model.parameters())
    assert torch.isfinite(model.lm_head.weight.grad).all()


def test_full_sft_epoch_counts_partial_accumulation(tmp_path):
    torch=pytest.importorskip('torch')
    from transformers import LlamaConfig,LlamaForCausalLM,TrainingArguments
    from persona_sdf.training.sft import make_trainer_class
    torch.set_num_threads(1)
    model=LlamaForCausalLM(LlamaConfig(vocab_size=49280,hidden_size=16,intermediate_size=24,
          num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,use_cache=False))
    data=[dict(input_ids=[1,5,6,2],attention_mask=[1]*4,labels=[-100,-100,6,2]) for _ in range(3)]
    args=TrainingArguments(output_dir=str(tmp_path),use_cpu=True,report_to='none',
          num_train_epochs=1,per_device_train_batch_size=1,gradient_accumulation_steps=2,
          save_strategy='no',disable_tqdm=True,remove_unused_columns=False)
    trainer=make_trainer_class()(model=model,args=args,train_dataset=data,
          data_collator=lambda rows:{k:torch.tensor([r[k] for r in rows]) for k in rows[0]})
    trainer.train()
    assert trainer.seen_rows==3 and trainer.seen_targets==6
    assert trainer.state.global_step==2


def test_checkpoint_resume_matches_uninterrupted_training(tmp_path):
    torch=pytest.importorskip('torch')
    from transformers import LlamaConfig,LlamaForCausalLM,TrainingArguments,TrainerCallback
    from persona_sdf.training.sft import make_trainer_class,completed_checkpoint
    torch.set_num_threads(1);torch.manual_seed(42)
    config=LlamaConfig(vocab_size=49280,hidden_size=16,intermediate_size=24,
        num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,use_cache=False)
    initial=LlamaForCausalLM(config).state_dict()
    data=[dict(input_ids=[1,5+i,15+i,2],attention_mask=[1]*4,
               labels=[-100,-100,15+i,2]) for i in range(7)]
    def build(path,callbacks=()):
        model=LlamaForCausalLM(config);model.load_state_dict(initial)
        args=TrainingArguments(output_dir=str(path),use_cpu=True,report_to='none',
            num_train_epochs=1,per_device_train_batch_size=1,gradient_accumulation_steps=2,
            learning_rate=1e-3,save_strategy='steps',save_steps=2,save_total_limit=2,
            disable_tqdm=True,remove_unused_columns=False,seed=42,data_seed=42)
        return make_trainer_class()(model=model,args=args,train_dataset=data,callbacks=list(callbacks),
            data_collator=lambda rows:{k:torch.tensor([r[k] for r in rows]) for k in rows[0]})
    baseline=build(tmp_path/'full');baseline.train()
    class Interrupt(TrainerCallback):
        def on_save(self,args,state,control,**kwargs):
            if state.global_step==2:raise KeyboardInterrupt('Simulated preemption')
    interrupted=build(tmp_path/'resume',[Interrupt()])
    with pytest.raises(KeyboardInterrupt):interrupted.train()
    checkpoint,metadata=completed_checkpoint(tmp_path/'resume')
    assert metadata['step']==2 and metadata['rows']==4 and metadata['targets']==8
    # An incomplete newer checkpoint must never replace the completed one.
    (tmp_path/'resume'/'checkpoint-3').mkdir()
    assert completed_checkpoint(tmp_path/'resume')[0]==checkpoint
    resumed=build(tmp_path/'resume');resumed.train(resume_from_checkpoint=str(checkpoint))
    assert resumed.seen_rows==baseline.seen_rows==7
    assert resumed.seen_targets==baseline.seen_targets==14
    assert resumed.state.global_step==baseline.state.global_step==4
    for name,value in baseline.model.state_dict().items():
        torch.testing.assert_close(value,resumed.model.state_dict()[name],rtol=0,atol=0)
