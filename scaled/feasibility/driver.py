"""Locked challenger interface for the independent full-budget run."""
import json
from pathlib import Path

import numpy as np
from .proxy import FeasibleProxy, inputs
from .covariance import solve_metric
from search_policy import SearchConfig, solve

LOCK=json.loads((Path(__file__).parent/'lock.json').read_text())
PROJECT=np.random.default_rng(3301).normal(size=(32,8))/np.sqrt(32)


def fit_proxy(x,y):
    _,idx=np.unique(x,axis=0,return_index=True)
    return FeasibleProxy(x[idx],y[idx],unknown_prior=LOCK['unknown_prior'])


def policy(method,x,ll,proxy,rng):
    base=(ll-ll.mean())/max(ll.std(),1.e-6)
    if method=='baseline':
        return base,{}
    if method not in ('fixed','learned'):
        raise ValueError('Select fixed or learned covariance')
    frequencies=np.zeros((len(x),32),dtype=np.float32)
    np.add.at(frequencies,(np.arange(len(x))[:,None],x),1/32)
    desc,pred=inputs(proxy,x,frequencies@PROJECT)
    config=SearchConfig(mode='fixed' if method=='fixed' else LOCK['modes'][1],scale=LOCK['scale'],step=LOCK['step'])
    optimizer=solve_metric if config.mode=='metric' else solve
    return optimizer(config,desc,pred,base,rng)
