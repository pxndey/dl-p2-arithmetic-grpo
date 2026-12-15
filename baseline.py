"""Single-device LoRA + GRPO training and deterministic inference.

Runs on CUDA (cluster/Colab), Apple Silicon (MPS) or CPU. --device auto picks cuda > mps > cpu.
CUDA keeps the starter kit's precision (BF16 on compute capability >= 8, else FP16);
MPS and CPU run in FP32, which is slower but avoids mixed-precision gaps on those backends.
"""
import argparse, csv, json, time
from pathlib import Path
from reward import messages, parse_answer, PROMPTS

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
CAP = 1_000_000
MAX_NEW_TOKENS_RULE = 128  # competition limit on generated tokens at inference
TARGETS = {'qv': ['q_proj', 'v_proj'], 'attn': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],  # r=14 qv and r=7 attn are both 946,176 params
           'qvd': ['q_proj', 'v_proj', 'down_proj'],   # attention + MLP output projection: r=4 is 823,296 params
           'mlp': ['up_proj', 'down_proj']}            # MLP only: r=3 is 829,440 params

def pick_device(name='auto'):
    import torch
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if name == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but not available.')
    if name == 'mps' and not torch.backends.mps.is_available(): raise RuntimeError('MPS requested but not available.')
    return name

def load_base(device='auto', attn='sdpa', precision='auto'):
    """Returns model, tokenizer, precision ('bf16' | 'fp16' | 'fp32') and device name.
    precision='auto' keeps the starter behaviour; pass 'fp32' to match the Mac runs exactly on a GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = pick_device(device)
    if device != 'cuda':
        precision = 'fp32'
    elif precision == 'auto':
        # V100/T4 do not support native BF16. No FlashAttention or vLLM required.
        precision = 'bf16' if torch.cuda.get_device_capability()[0] >= 8 else 'fp16'
    dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[precision]
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, attn_implementation=attn).to(device)
    print(f'Device: {device}  precision: {precision}')
    return model, tok, precision, device

def device_stats(device):
    import torch
    if device == 'cuda':
        return {'gpu': torch.cuda.get_device_name(), 'peak_allocated_gib': torch.cuda.max_memory_allocated()/2**30}
    if device == 'mps':
        import platform
        return {'gpu': f'Apple MPS ({platform.machine()})', 'mps_driver_allocated_gib': torch.mps.driver_allocated_memory()/2**30}
    return {'gpu': 'cpu', 'peak_allocated_gib': None}

def train(a):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    from reward import arithmetic_reward, partial_reward, step_reward
    set_seed(a.seed)
    model,tok,precision,device=load_base(a.device,precision=a.precision)
    targets=TARGETS[a.targets]
    if a.init_adapter:  # continue training an existing adapter (same LoRA shape) instead of a fresh one
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,str(a.init_adapter),is_trainable=True)
    else:
        model=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=a.rank,lora_alpha=2*a.rank,target_modules=targets,lora_dropout=0.0,bias='none'))
    # FP32 trainable adapters are important for FP16 gradient scaling.
    for p in model.parameters():
        if p.requires_grad: p.data=p.data.float()
    n=sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,}'); assert 0<n<=CAP
    with open(a.data,newline='') as f: rows=list(csv.DictReader(f))
    keep=set(a.difficulties.split(','))
    rows=[r for r in rows if r['difficulty'] in keep]
    if a.expr_regex:  # keep only questions whose expression matches (e.g. one question form)
        import re
        rows=[r for r in rows if re.fullmatch(a.expr_regex,r['expression'])]
    print(f'Training rows: {len(rows)} ({a.difficulties}{", "+a.expr_regex if a.expr_regex else ""})  prompt: {a.prompt}  reward: {a.reward}')
    # TRL truncates prompts from the LEFT at max_prompt_length, which can cut off the question itself.
    longest=max(len(tok(tok.apply_chat_template(messages(r['expression'],a.prompt),tokenize=False,add_generation_prompt=True),add_special_tokens=False)['input_ids']) for r in rows)
    print(f'Longest training prompt: {longest} tokens (max_prompt_length={a.max_prompt_len})')
    if longest>a.max_prompt_len: print(f'WARNING: prompts longer than {a.max_prompt_len} tokens will be truncated from the left during training; use --max-prompt-len {longest}')
    ds=Dataset.from_list([{'prompt':messages(r['expression'],a.prompt),'answer':int(r['answer']),'expression':r['expression']} for r in rows])
    # Starter: 4 completions per prompt; 2 completions per forward/backward microbatch. TRL generates batch*accum completions
    # per optimizer step, so each step sees batch*accum/num_gen prompts (starter: 2; G=8 with the starter batch: only 1).
    assert (a.batch*a.accum)%a.num_gen==0, f'--batch {a.batch} x --accum {a.accum} must be a multiple of --num-gen {a.num_gen}'
    print(f'GRPO: {a.num_gen} completions per prompt, {a.batch*a.accum//a.num_gen} prompts per optimizer step, beta={a.beta}')
    cfg=GRPOConfig(output_dir=str(a.output),max_steps=a.steps,per_device_train_batch_size=a.batch,gradient_accumulation_steps=a.accum,num_generations=a.num_gen,max_prompt_length=a.max_prompt_len,max_completion_length=a.max_tokens,learning_rate=a.lr,temperature=a.temp,top_p=1.0,top_k=None,beta=a.beta,loss_type='grpo',num_iterations=1,fp16=precision=='fp16',bf16=precision=='bf16',use_cpu=device=='cpu',gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},use_vllm=False,logging_steps=5,save_strategy='steps' if a.save_every else 'no',save_steps=a.save_every or 500,save_only_model=True,report_to='none',remove_unused_columns=False,seed=a.seed)
    trainer=GRPOTrainer(model=model,args=cfg,processing_class=tok,reward_funcs={'orig':arithmetic_reward,'partial':partial_reward,'step':step_reward}[a.reward],train_dataset=ds)
    start=time.monotonic()
    if device=='cuda': torch.cuda.reset_peak_memory_stats()
    trainer.train()
    trainer.save_model(str(a.output/'adapter')); tok.save_pretrained(str(a.output/'adapter'))
    a.output.mkdir(parents=True,exist_ok=True)
    cfg_used={k:(str(v) if isinstance(v,Path) else v) for k,v in vars(a).items()}
    (a.output/'adapter'/'run_config.json').write_text(json.dumps(cfg_used,indent=2))
    (a.output/'history.json').write_text(json.dumps(trainer.state.log_history,indent=2))
    stats={'trainable_parameters':n,'seconds':time.monotonic()-start,'device':device,'precision':precision,**device_stats(device),'steps':a.steps,'max_tokens':a.max_tokens,'seed':a.seed}
    (a.output/'stats.json').write_text(json.dumps(stats,indent=2)); print(stats)

def predict(a):
    import torch
    from peft import PeftModel
    assert 0<a.max_tokens<=MAX_NEW_TOKENS_RULE, f'max_new_tokens must be <= {MAX_NEW_TOKENS_RULE}'
    model,tok,_,device=load_base(a.device,precision=a.precision)
    if a.adapter: model=PeftModel.from_pretrained(model,str(a.adapter))
    # Use the prompt the adapter was trained with unless --prompt is given explicitly.
    saved=a.adapter/'run_config.json' if a.adapter else None
    if a.prompt is None: a.prompt=json.loads(saved.read_text()).get('prompt','orig') if saved and saved.exists() else 'orig'
    print(f'Prompt: {a.prompt}')
    model.eval(); model.config.use_cache=True
    with open(a.data,newline='') as f: rows=list(csv.DictReader(f))
    if a.limit: rows=rows[:a.limit]
    preds=[]; traces=[]
    for i in range(0,len(rows),a.batch):
        batch=rows[i:i+a.batch]
        prompts=[tok.apply_chat_template(messages(r['expression'],a.prompt),tokenize=False,add_generation_prompt=True) for r in batch]
        inputs=tok(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to(device)
        with torch.inference_mode():
            ids=model.generate(**inputs,max_new_tokens=a.max_tokens,do_sample=False,pad_token_id=tok.pad_token_id,use_cache=True)
        texts=tok.batch_decode(ids[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
        for r,t in zip(batch,texts):
            pred=parse_answer(t); preds.append({'id':r['id'],'answer':pred}); traces.append({'id':r['id'],'completion':t,'prediction':pred})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','answer']); w.writeheader(); w.writerows(preds)
    a.output.with_suffix('.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in traces))
    if rows and 'answer' in rows[0]:
        for level in ('all','easy','medium','hard'):
            pairs=[(r,p) for r,p in zip(rows,preds) if level=='all' or r['difficulty']==level]
            if pairs: print(f'{level}: {sum(int(r["answer"])==p["answer"] for r,p in pairs)/len(pairs):.2%} (n={len(pairs)})')
    print(f'Saved {len(preds)} predictions to {a.output}')

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='mode',required=True)
    t=sub.add_parser('train'); t.add_argument('--data',type=Path,default=Path('train.csv')); t.add_argument('--output',type=Path,default=Path('run')); t.add_argument('--steps',type=int,default=150); t.add_argument('--rank',type=int,default=8); t.add_argument('--lr',type=float,default=2e-5); t.add_argument('--seed',type=int,default=42); t.add_argument('--device',default='auto',choices=['auto','cuda','mps','cpu']); t.add_argument('--prompt',default='orig',choices=list(PROMPTS)); t.add_argument('--targets',default='qv',choices=list(TARGETS)); t.add_argument('--difficulties',default='easy,medium,hard'); t.add_argument('--num-gen',dest='num_gen',type=int,default=4); t.add_argument('--temp',type=float,default=0.9); t.add_argument('--reward',default='orig',choices=['orig','partial','step']); t.add_argument('--max-prompt-len',dest='max_prompt_len',type=int,default=128,help='TRL max_prompt_length (starter: 128; steps prompt needs 131, split 186)'); t.add_argument('--expr-regex',dest='expr_regex',default=None,help='train only on expressions fully matching this regex'); t.add_argument('--init-adapter',dest='init_adapter',type=Path,default=None,help='start from this adapter instead of a fresh LoRA'); t.add_argument('--save-every',dest='save_every',type=int,default=0,help='save adapter checkpoints every N steps (0 = only final)'); t.add_argument('--max-tokens',dest='max_tokens',type=int,default=128,help='max completion length during GRPO sampling (starter baseline used 64)')
    t.add_argument('--beta',type=float,default=0.02,help='KL penalty. For a LoRA model TRL measures the KL against the BASE model (adapter disabled), so use 0 when starting from --init-adapter')
    t.add_argument('--batch',type=int,default=2,help='completions per forward/backward microbatch'); t.add_argument('--accum',type=int,default=4,help='gradient accumulation; batch*accum must be a multiple of --num-gen')
    t.add_argument('--precision',default='auto',choices=['auto','fp32','bf16','fp16'],help='CUDA only; auto = starter behaviour (bf16/fp16)')
    e=sub.add_parser('predict'); e.add_argument('--device',default='auto',choices=['auto','cuda','mps','cpu']); e.add_argument('--max-tokens',dest='max_tokens',type=int,default=128,help='max new tokens at inference, <=128 by competition rules (starter baseline used 64)'); e.add_argument('--data',type=Path,default=Path('validation.csv')); e.add_argument('--adapter',type=Path); e.add_argument('--output',type=Path,default=Path('predictions.csv')); e.add_argument('--batch',type=int,default=8); e.add_argument('--limit',type=int,default=0); e.add_argument('--prompt',default=None,choices=list(PROMPTS)); e.add_argument('--precision',default='auto',choices=['auto','fp32','bf16','fp16'],help='CUDA only; auto = starter behaviour (bf16/fp16)')
    a=p.parse_args(); (train if a.mode=='train' else predict)(a)
