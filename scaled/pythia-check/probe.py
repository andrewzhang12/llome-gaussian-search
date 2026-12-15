"""Local GPU pilot for the full Pythia checkpoint on abstract Ehrlich integer edits."""
import ast
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from warmstart import warm_start, RELEASED_TASK_SEED
from synthetic import EhrlichTask
from editor import training_pairs

RANK = 8
DEVICE = "mps"
EXPECTED = "ab496f1c3fd79e3c749a9d5414136a2c8e4224f94eecb261970315cdb0f813fe"


class Adapter(nn.Module):
    """Frozen fused QKV plus a trained low-rank correction in float32."""
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features,RANK,bias=False,device=DEVICE,dtype=torch.float32)
        self.up = nn.Linear(RANK,base.out_features,bias=False,device=DEVICE,dtype=torch.float32)
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        return self.base(x) + (2*self.up(self.down(x.float()))).to(x.dtype)


def prompt(row):
    return "<inc> " + str(row.tolist()) + "\n"


def pack(tok, pairs, x):
    xs, targets = [], []
    for a,b in pairs:
        prefix = tok.encode(prompt(x[a]),add_special_tokens=False)
        body = tok.encode(str(x[b].tolist()),add_special_tokens=False) + [tok.eos_token_id]
        xs.append(prefix + body)
        targets.append([-100]*len(prefix)+body)
    width = max(map(len,xs))
    def pad(arr,value):
        return torch.tensor([r+[value]*(width-len(r)) for r in arr],device=DEVICE)
    return dict(input_ids=pad(xs,tok.pad_token_id),labels=pad(targets,-100),
                attention_mask=pad([[1]*len(r) for r in xs],0))


@torch.no_grad()
def sample(net, tok, x, task):
    net.eval()
    inputs = tok([prompt(r) for r in x],padding=True,return_tensors="pt").to(DEVICE)
    start=time.perf_counter()
    out=net.generate(**inputs,do_sample=False,max_new_tokens=112,use_cache=True,
                     pad_token_id=tok.pad_token_id)
    torch.mps.synchronize()
    elapsed=time.perf_counter()-start
    suffix=out[:,inputs.input_ids.shape[1]:]
    samples=[]
    for text in tok.batch_decode(suffix,skip_special_tokens=True):
        match = re.match(r'^\s*(\[[0-9 ,\s]+\])',text)
        row = ast.literal_eval(match.group(1)) if match else None
        valid = isinstance(row,list) and len(row)==32 and all(isinstance(t,int) and 0<=t<32 for t in row)
        score = float(task.score([row])[0]) if valid else None
        samples.append(dict(valid_format=valid, feasible=bool(valid and np.isfinite(score)),
                            score=score if valid and np.isfinite(score) else None, text=text))
    return dict(wall_seconds=elapsed, completion_positions=int(suffix.shape[1]), samples=samples)


def main():
    path=HERE/"checkpoint"
    with (path/"model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==EXPECTED
    assert torch.backends.mps.is_available()
    torch.manual_seed(277); torch.set_num_threads(2)
    rng=np.random.default_rng(277)
    task=EhrlichTask(seed=RELEASED_TASK_SEED,length=32,alphabet_size=32,motif_count=4,motif_length=4,quantization=4)
    x,y=warm_start(task,RELEASED_TASK_SEED)
    pairs=training_pairs(x,y,rng)
    parents=np.unique(x[pairs[:,0]],axis=0)
    prompts=parents[rng.choice(len(parents),4,replace=False)]
    hold=set(map(tuple,prompts))
    pairs=np.array([p for p in pairs if tuple(x[p[0]]) not in hold and tuple(x[p[1]]) not in hold])
    take=rng.permutation(len(pairs))[:min(96,len(pairs))]
    pairs=pairs[take]
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    tok.pad_token=tok.eos_token;tok.padding_side="left"
    net=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float32,attn_implementation="eager").to(DEVICE)
    net.requires_grad_(False)
    base_params=sum(t.numel() for t in net.parameters())
    for layer in net.gpt_neox.layers:
        layer.attention.query_key_value=Adapter(layer.attention.query_key_value)
    trainable=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(trainable,lr=0.0002)
    info={"device":DEVICE,"compute_dtype":"float32","base_parameters":base_params,"trainable_parameters":sum(p.numel() for p in trainable),
          "train_pairs":len(pairs),"checkpoint_sha256":EXPECTED,"held_out_parents":prompts.tolist()}
    info["before"]=sample(net,tok,prompts,task)
    (HERE/"progress.json").write_text(json.dumps(info,indent=2))
    losses=[]
    net.train()
    start=time.perf_counter()
    for i in range(0,len(pairs),4):
        batch=pack(tok,pairs[i:i+4],x)
        opt.zero_grad(set_to_none=True)
        loss=net(**batch,use_cache=False).loss
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite training loss at step {i//4+1}")
        loss.backward()
        nn.utils.clip_grad_norm_(trainable,1.)
        opt.step()
        losses.append(loss.item())
        if len(losses)%6==0:
            print("optimizer steps",len(losses), "loss",losses[-1],flush=True)
    torch.mps.synchronize()
    info.update(train_seconds=time.perf_counter()-start,train_losses=losses)
    torch.save({n:p.detach().cpu() for n,p in net.named_parameters() if p.requires_grad}, HERE/"qkv-adapters.pt")
    info["after"]=sample(net,tok,prompts,task)
    (HERE/"result.json").write_text(json.dumps(info,indent=2)+"\n")
    print("Saved Pythia GPU trial",info["train_seconds"],flush=True)


if __name__=="__main__":
    main()
