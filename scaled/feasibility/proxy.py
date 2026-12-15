"""Two-part proxy for the fixed-length abstract-symbol puzzle."""
import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge


def fitness_features(x):
    # Sparse within-string counts; no frequencies or masks from the hidden puzzle.
    x = np.asarray(x,dtype=np.int64)
    cols = [x]
    offset = 32
    for lag in (1,2,3,4,5,6):
        cols.append(offset + 32*x[:,:-lag] + x[:,lag:])
        offset += 32**2
    for a,b in ((1,1),(1,2),(2,1),(2,2),(1,3),(3,1)):
        cols.append(offset + 1024*x[:,:-a-b]+32*x[:,a:-b]+x[:,a+b:])
        offset += 32**3
    idx=np.column_stack(cols)
    rowptr=np.arange(0,idx.size+1,idx.shape[1])
    mat=sparse.csr_matrix((np.ones(idx.size),idx.ravel(),rowptr),shape=(len(x),offset))
    mat.sum_duplicates()
    mat.data=np.log1p(mat.data)/np.sqrt(32)
    return mat


def transition_codes(x):
    x=np.asarray(x,dtype=np.int64)
    return x[:,:-1]*32+x[:,1:]


class FeasibleProxy:
    def __init__(self,x,y,unknown_prior=.45):
        x=np.asarray(x)
        y=np.asarray(y)
        finite=np.isfinite(y)
        if not np.any(finite):
            raise ValueError('Need initially scored feasible puzzle strings')
        good=transition_codes(x[finite])
        legal=np.zeros(1024,dtype=bool)
        legal[good.ravel()]=True
        self.edge_probability=np.where(legal,1.,unknown_prior)
        # Given the task's stated pairwise validity rule, an invalid observed
        # string with exactly one unresolved edge certifies that edge is illegal.
        for row in transition_codes(x[~finite]):
            unresolved=np.unique(row[~legal[row]])
            if len(unresolved)==1:
                self.edge_probability[unresolved[0]]=0.
        self.regression=Ridge(alpha=.3,solver='lsqr').fit(fitness_features(x[finite]),y[finite])

    def predict(self,strings):
        codes=transition_codes(strings)
        # Repetition of the same unresolved edge is one uncertainty event.
        unique=np.sort(codes,axis=1)
        first=np.column_stack([np.ones(len(unique),dtype=bool),np.diff(unique,axis=1)!=0])
        prob=np.prod(np.where(first,self.edge_probability[unique],1.),axis=1)
        fitness=np.clip(self.regression.predict(fitness_features(strings)),0.,1.)
        utility=prob*(fitness+.05)-.05
        return prob,fitness,utility


def inputs(model,strings,token_projection):
    prob,fitness,pred=model.predict(strings)
    return np.column_stack((prob,fitness,token_projection[:,:6])),pred
