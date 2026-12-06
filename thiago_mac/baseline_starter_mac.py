"""Single-device LoRA + GRPO training and deterministic inference.

Runs on CUDA (cluster/Colab), Apple Silicon (MPS) or CPU. --device auto picks cuda > mps > cpu.
CUDA keeps the starter kit's precision (BF16 on compute capability >= 8, else FP16);
MPS and CPU run in FP32, which is slower but avoids mixed-precision gaps on those backends.
"""
import argparse, csv, json, time
from pathlib import Path
from reward import messages, parse_answer

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
CAP = 1_000_000
MAX_NEW_TOKENS_RULE = 128  # competition limit on generated tokens at inference

def pick_device(name='auto'):
    import torch
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if name == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but not available.')
    if name == 'mps' and not torch.backends.mps.is_available(): raise RuntimeError('MPS requested but not available.')
    return name

def load_base(device='auto'):
    """Returns model, tokenizer, precision ('bf16' | 'fp16' | 'fp32') and device name."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = pick_device(device)
    if device == 'cuda':
        # V100/T4 do not support native BF16. No FlashAttention or vLLM required.
        precision = 'bf16' if torch.cuda.get_device_capability()[0] >= 8 else 'fp16'
    else:
        precision = 'fp32'
    dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[precision]
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, attn_implementation='sdpa').to(device)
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
    from reward import arithmetic_reward
    set_seed(a.seed)
    model,tok,precision,device=load_base(a.device)
    model=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=a.rank,lora_alpha=2*a.rank,target_modules=['q_proj','v_proj'],lora_dropout=0.0,bias='none'))
    # FP32 trainable adapters are important for FP16 gradient scaling.
    for p in model.parameters():
        if p.requires_grad: p.data=p.data.float()
    n=sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,}'); assert 0<n<=CAP
    with open(a.data,newline='') as f: rows=list(csv.DictReader(f))
    ds=Dataset.from_list([{'prompt':messages(r['expression']),'answer':int(r['answer'])} for r in rows])
    # 4 completions per prompt; 2 completions per forward/backward microbatch.
    cfg=GRPOConfig(output_dir=str(a.output),max_steps=a.steps,per_device_train_batch_size=2,gradient_accumulation_steps=4,num_generations=4,max_prompt_length=128,max_completion_length=a.max_tokens,learning_rate=a.lr,temperature=0.9,top_p=1.0,top_k=None,beta=0.02,loss_type='grpo',num_iterations=1,fp16=precision=='fp16',bf16=precision=='bf16',use_cpu=device=='cpu',gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},use_vllm=False,logging_steps=5,save_strategy='no',report_to='none',remove_unused_columns=False,seed=a.seed)
    trainer=GRPOTrainer(model=model,args=cfg,processing_class=tok,reward_funcs=arithmetic_reward,train_dataset=ds)
    start=time.monotonic()
    if device=='cuda': torch.cuda.reset_peak_memory_stats()
    trainer.train()
    trainer.save_model(str(a.output/'adapter')); tok.save_pretrained(str(a.output/'adapter'))
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'history.json').write_text(json.dumps(trainer.state.log_history,indent=2))
    stats={'trainable_parameters':n,'seconds':time.monotonic()-start,'device':device,'precision':precision,**device_stats(device),'steps':a.steps,'max_tokens':a.max_tokens,'seed':a.seed}
    (a.output/'stats.json').write_text(json.dumps(stats,indent=2)); print(stats)

def predict(a):
    import torch
    from peft import PeftModel
    assert 0<a.max_tokens<=MAX_NEW_TOKENS_RULE, f'max_new_tokens must be <= {MAX_NEW_TOKENS_RULE}'
    model,tok,_,device=load_base(a.device)
    if a.adapter: model=PeftModel.from_pretrained(model,str(a.adapter))
    model.eval(); model.config.use_cache=True
    with open(a.data,newline='') as f: rows=list(csv.DictReader(f))
    if a.limit: rows=rows[:a.limit]
    preds=[]; traces=[]
    for i in range(0,len(rows),a.batch):
        batch=rows[i:i+a.batch]
        prompts=[tok.apply_chat_template(messages(r['expression']),tokenize=False,add_generation_prompt=True) for r in batch]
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
    t=sub.add_parser('train'); t.add_argument('--data',type=Path,default=Path('train.csv')); t.add_argument('--output',type=Path,default=Path('run')); t.add_argument('--steps',type=int,default=150); t.add_argument('--rank',type=int,default=8); t.add_argument('--lr',type=float,default=2e-5); t.add_argument('--seed',type=int,default=42); t.add_argument('--device',default='auto',choices=['auto','cuda','mps','cpu']); t.add_argument('--max-tokens',dest='max_tokens',type=int,default=128,help='max completion length during GRPO sampling (starter baseline used 64)')
    e=sub.add_parser('predict'); e.add_argument('--device',default='auto',choices=['auto','cuda','mps','cpu']); e.add_argument('--max-tokens',dest='max_tokens',type=int,default=128,help='max new tokens at inference, <=128 by competition rules (starter baseline used 64)'); e.add_argument('--data',type=Path,default=Path('validation.csv')); e.add_argument('--adapter',type=Path); e.add_argument('--output',type=Path,default=Path('predictions.csv')); e.add_argument('--batch',type=int,default=8); e.add_argument('--limit',type=int,default=0)
    a=p.parse_args(); (train if a.mode=='train' else predict)(a)
