import sys,time,json
import numpy as np
import torch
from editor import Editor

torch.set_num_threads(4)
device=sys.argv[1]
e=Editor(41,device)
rng=np.random.default_rng(21)
x=np.zeros((256,32),dtype=int)
for i in range(len(x)):
    x[i,rng.choice(32,4,False)]=rng.integers(1,32,4)
y=rng.random(len(x))
t=time.monotonic()
fit=e.fit(x,y,steps=12)
dt=time.monotonic()-t
t=time.monotonic()
for i in range(3):
    out,lp=e.propose(x,i,.9)
print(json.dumps(dict(device=device,params=sum(p.numel() for p in e.net.parameters()),training_12=dt,sampling_768=time.monotonic()-t,finite=bool(np.isfinite(lp).all()),fit=fit)))
