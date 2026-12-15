"""An anisotropic search metric inferred from the current candidate distribution."""
import numpy as np
from scipy.special import softmax
from search_policy import descriptor_matrix


def solve_metric(config, descriptors, predicted, base_logits, rng):
    """Precondition Gaussian probes by shrinkage-inverse candidate Fisher information.

    A direction that tips the current pool's sampling probabilities sharply is
    probed less strongly. The additional rank-one term damps directions that
    strongly change expected proxy feasibility. The trace is held fixed.
    """
    x=descriptor_matrix(descriptors)
    feasible=np.asarray(descriptors)[:,0]
    reward=np.asarray(predicted)
    reward=(reward-reward.mean())/max(reward.std(),1e-8)
    d=x.shape[1]
    eye=np.eye(d)
    covariance=eye.copy()
    mean=np.zeros(d)
    for _ in range(config.iterations):
        eigen,vectors=np.linalg.eigh(covariance)
        root=(vectors*np.sqrt(eigen))@vectors.T
        z=rng.normal(size=(config.pairs,d))
        steps=z@root.T
        offset=config.scale*steps
        probes=np.concatenate([mean+offset,mean-offset])
        prob=softmax(base_logits[:,None]+x@probes.T,axis=0)
        a,b=np.split(reward@prob,2)
        mean+=config.step*((a-b)@steps)/(2*config.pairs*config.scale)
        norm=np.linalg.norm(mean)
        if norm>config.radius:
            mean*=config.radius/norm
        mass=prob.mean(axis=1)
        centered=x-mass@x
        fisher=(centered.T*mass)@centered
        change=(mass*(feasible-mass@feasible))@centered
        metric=.6*eye+fisher+3*np.outer(change,change)
        var,vec=np.linalg.eigh(metric)
        inverse=(vec*(1/var))@vec.T
        target=inverse*d/np.trace(inverse)
        covariance=.5*covariance+.5*target
    logits=base_logits+x@mean
    return logits,dict(proxy_expectation=float(reward@softmax(logits)),
                       condition_number=float(np.linalg.cond(covariance)),
                       mean_norm=float(np.linalg.norm(mean)),covariance_trace=float(np.trace(covariance)),
                       calls=config.iterations*config.pairs*2)
