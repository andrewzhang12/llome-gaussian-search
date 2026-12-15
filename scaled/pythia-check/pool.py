"""Shared Pythia proposal pool. Compare the locked policies with archived-label proxies."""
import ast
import json
import re
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from probe import HERE, DEVICE, Adapter, prompt
from warmstart import warm_start, RELEASED_TASK_SEED
from synthetic import EhrlichTask
from feasibility.driver import fit_proxy, policy


@torch.inference_mode()
def main():
    torch.manual_seed(193)
    torch.set_num_threads(2)
    rng = np.random.default_rng(193)
    task=EhrlichTask(seed=RELEASED_TASK_SEED,length=32,alphabet_size=32,motif_count=4,motif_length=4,quantization=4)
    x,y=warm_start(task,RELEASED_TASK_SEED)
    archive=set(map(tuple,x))
    idx=np.unique(x,axis=0,return_index=True)[1]
    top=idx[np.argsort(-y[idx],kind="stable")[:200]]
    tok=AutoTokenizer.from_pretrained(HERE/"checkpoint",local_files_only=True)
    tok.pad_token=tok.eos_token;tok.padding_side="left"
    net=AutoModelForCausalLM.from_pretrained(HERE/"checkpoint",local_files_only=True,dtype=torch.float32,attn_implementation="eager").to(DEVICE)
    net.requires_grad_(False)
    for layer in net.gpt_neox.layers:
        layer.attention.query_key_value=Adapter(layer.attention.query_key_value)
    sd=torch.load(HERE/"qkv-adapters.pt",map_location="cpu",weights_only=True)
    assert sd.keys()=={n for n,p in net.named_parameters() if p.requires_grad}
    net.load_state_dict(sd,strict=False)
    net.eval()
    records = {}
    valid = 0
    start = time.perf_counter()
    for batch in range(16):
        prompts=[prompt(row) for row in x[rng.choice(top,24,replace=False)]]
        inputs=tok(prompts,padding=True,return_tensors="pt").to(DEVICE)
        temp=[.7,.85,1.,1.15][batch%4]
        output=net.generate(**inputs,do_sample=True,temperature=temp,top_k=0,
                            max_new_tokens=104,use_cache=True,pad_token_id=tok.pad_token_id)
        suffix=output[:,inputs.input_ids.shape[1]:]
        for i,text in enumerate(tok.batch_decode(suffix,skip_special_tokens=True)):
            match=re.match(r'^\s*(\[[0-9 ,\s]+\])',text)
            if not match: continue
            try: row=ast.literal_eval(match[1])
            except (ValueError,SyntaxError): continue
            if not isinstance(row,list) or len(row)!=32 or not all(isinstance(t,int) and 0<=t<32 for t in row):
                continue
            valid+=1
            key=tuple(row)
            if key not in records and key not in archive:
                records[key]=prompts[i]
        print("generated",24*(batch+1),"novel parseable",len(records),flush=True)
    if len(records)<32: raise RuntimeError("Too few valid proposals for the specified batch")
    candidates=np.asarray(list(records)); sources=list(records.values())
    ll=[]
    for j in range(0,len(candidates),12):
        tokens=[]; labels=[]
        for src,child in zip(sources[j:j+12],candidates[j:j+12]):
            p=tok.encode(src,add_special_tokens=False)
            c=tok.encode(str(child.tolist()),add_special_tokens=False)
            tokens.append(p+c);labels.append([-100]*len(p)+c)
        w=max(map(len,tokens))
        ids=torch.tensor([q+[0]*(w-len(q)) for q in tokens],device=DEVICE)
        labs=torch.tensor([q+[-100]*(w-len(q)) for q in labels],device=DEVICE)[:,1:]
        logits=net(ids,use_cache=False).logits[:,:-1]
        losses=torch.nn.functional.cross_entropy(logits.transpose(1,2),labs,reduction="none")
        ll.extend((-losses.sum(1)/(labs!=-100).sum(1)).cpu().tolist())
    outcomes=[]
    proxy=fit_proxy(x,y)
    for seed in range(20):
        noise=np.random.default_rng(901+seed).gumbel(size=len(candidates))
        for method in ["baseline","fixed","learned"]:
            ranks,_=policy(method,candidates,np.array(ll),proxy,np.random.default_rng(300+seed))
            selected=np.argpartition(ranks+noise,-32)[-32:]
            true=task.score(candidates[selected])
            outcomes.append(dict(seed=seed,method=method,best_new=float(np.where(np.isfinite(true),true,0).max()),
                                 feasible=float(np.isfinite(true).mean())))
    data=dict(proposals=384,parseable=valid,novel_distinct=len(records),paid_per_draw=32,
              repeat_draws=20,old_best=float(max(y)),elapsed_s=time.perf_counter()-start,outcomes=outcomes)
    (HERE/"pool-result.json").write_text(json.dumps(data,indent=2)+"\n")
    print("Completed proposal-pool check",flush=True)


if __name__=="__main__":
    main()
