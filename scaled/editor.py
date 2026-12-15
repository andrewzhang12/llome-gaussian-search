"""Compact causal LLaMA-style sequence-to-sequence editor for the Ehrlich puzzle."""
import math
import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F


class Layer(nn.Module):
    def __init__(self, width=96, heads=4, hidden=256):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.norm1 = nn.RMSNorm(width)
        self.norm2 = nn.RMSNorm(width)
        self.qkv = nn.Linear(width, 3*width, bias=False)
        self.attn_out = nn.Linear(width, width, bias=False)
        self.up = nn.Linear(width, hidden*2, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x, cos, sin, cache):
        b,n,d = x.shape
        q,k,v = self.qkv(self.norm1(x)).reshape(b,n,3,self.heads,self.head_width).permute(2,0,3,1,4).unbind()
        def rotate(a):
            left,right=a.chunk(2,dim=-1)
            return torch.cat((left*cos-right*sin,right*cos+left*sin),dim=-1)
        q,k = rotate(q),rotate(k)
        if cache is not None:
            k=torch.cat((cache[0],k),dim=2)
            v=torch.cat((cache[1],v),dim=2)
        y=F.scaled_dot_product_attention(q,k,v,is_causal=cache is None and n>1)
        x=x+self.attn_out(y.transpose(1,2).reshape(b,n,d))
        gate,up=self.up(self.norm2(x)).chunk(2,dim=-1)
        return x+self.down(F.silu(gate)*up),(k,v)


class SmallLM(nn.Module):
    def __init__(self, alphabet=32,width=96,layers=2):
        super().__init__()
        self.emb=nn.Embedding(alphabet+1,width)
        self.layers=nn.ModuleList([Layer(width) for _ in range(layers)])
        self.norm=nn.RMSNorm(width)
        self.out=nn.Linear(width,alphabet,bias=False)
        phase=torch.arange(100)[:,None] * (10000**(-torch.arange(0,24,2)/24))[None,:]
        self.register_buffer("cos",phase.cos())
        self.register_buffer("sin",phase.sin())

    def forward(self,tokens,offset=0,caches=None):
        x=self.emb(tokens)
        sl=slice(offset,offset+x.size(1))
        out=[]
        for i,layer in enumerate(self.layers):
            x,cache=layer(x,self.cos[sl],self.sin[sl],None if caches is None else caches[i])
            out.append(cache)
        return self.out(self.norm(x)),out


def training_pairs(x,y,rng,limit=4000):
    # Use close, strictly improving neighbors. Limit pair-table size on large histories.
    unique=np.unique(x,axis=0,return_index=True)[1]
    if len(unique)>limit:
        unique=rng.choice(unique,limit,replace=False)
    source=x[unique]
    labels=y[unique]
    pairs=[]
    for start in range(0,len(source),128):
        stop=min(start+128,len(source))
        h=cdist(source[start:stop],source,metric="hamming")
        h[labels[None,:]<=labels[start:stop,None]]=1.1
        nearest=np.argpartition(h,min(3,len(source)-1),axis=1)[:,:4]
        for i,row in enumerate(nearest):
            for j in row[h[i,row]<=.25]:
                pairs.append((unique[start+i],unique[j]))
    if not pairs:
        idx=unique[np.isfinite(labels)]
        return np.column_stack((idx,idx))
    pairs=np.asarray(pairs)
    fully=np.isfinite(y[pairs]).all(axis=1)
    both,partial=pairs[fully],pairs[~fully]
    if len(partial)>max(1,len(both)//9):
        partial=partial[rng.choice(len(partial),max(1,len(both)//9),replace=False)]
    return np.concatenate((both,partial))


class Editor:
    def __init__(self,seed,device="cpu"):
        torch.manual_seed(seed)
        self.device=torch.device(device)
        self.net=SmallLM().to(self.device)
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=8e-4)
        self.rng=np.random.default_rng(seed)
        self.alphabet_size=32

    def fit(self,x,y,steps=96):
        pairs=training_pairs(x,y,self.rng)
        self.net.train()
        loss_sum=torch.zeros((),device=self.device)
        for _ in range(steps):
            src,tgt=pairs[self.rng.integers(len(pairs),size=32)].T
            parent=torch.as_tensor(x[src],dtype=torch.long,device=self.device)
            child=torch.as_tensor(x[tgt],dtype=torch.long,device=self.device)
            tokens=torch.cat((parent,torch.full_like(parent[:,:1],32),child[:,:-1]),dim=1)
            logits,_=self.net(tokens)
            aligned=logits[:,32:]+2*F.one_hot(parent,32)
            loss=F.cross_entropy(aligned.reshape(-1,32),child.flatten())
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(),1.)
            self.opt.step()
            loss_sum+=loss.detach()
        return {"pairs":len(pairs),"steps":steps,"mean_loss":float((loss_sum/steps).cpu())}

    @torch.inference_mode()
    def propose(self,parents,seed,temps):
        self.net.eval()
        b,n=parents.shape
        device=self.device
        x=torch.as_tensor(parents,dtype=torch.long,device=device)
        u=torch.tensor(np.random.default_rng(seed).random((b,n)),dtype=torch.float32,device=device)
        temps=torch.as_tensor(temps,dtype=torch.float32,device=device).reshape(-1,1)
        t=torch.cat((x,torch.full((b,1),32,dtype=torch.long,device=device)),dim=1)
        logits,caches=self.net(t)
        selected=[]
        likelihood=torch.zeros(b,device=device)
        indices=torch.arange(b,device=device)
        for pos in range(n):
            base=logits[:,-1]+2*F.one_hot(x[:,pos],32)
            probs=(base/temps).softmax(-1)
            token=(probs.cumsum(-1)<u[:,pos,None]).sum(-1).clamp_max(31)
            selected.append(token)
            likelihood+=base.log_softmax(-1)[indices,token]
            if pos<n-1:
                logits,caches=self.net(token[:,None],n+1+pos,caches)
        return torch.stack(selected,dim=1).cpu().numpy(),(likelihood/n).cpu().numpy()
