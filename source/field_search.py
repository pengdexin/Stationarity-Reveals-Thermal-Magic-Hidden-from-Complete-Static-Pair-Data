"""Discovery only: symmetric orbit LP for the four-vertex decorated cycle."""
import numpy as np
from scipy.optimize import linprog
from quantum_check import data
rng=np.random.default_rng(197)
# interleaved order V,D,V,D,...; pair class by initial parity and distance
pairs=[[(k,(k+r)%8) for k in range(t,8,2)] for t in [0,1] for r in [2,4]]+ [[(k,(k+d)%8) for k in range(0,8,2) for d in (r,-r)] for r in [1,3]]
w=rng.choice(6,(35000,8),p=[.36,.05,.055,.055,.24,.24]);w=np.vstack([w,np.full((1,8),4),np.zeros((1,8),int)])
v=np.eye(3,dtype=int)[w//2]*(1-2*(w%2))[:,:,None]
A=np.array([np.ones(len(w)),v[:,::2,0].mean(1),v[:,1::2,0].mean(1)]+[np.mean([v[:,i,p]*v[:,j,p] for i,j in L],0) for p in range(3) for L in pairs]);A,ix=np.unique(A,axis=1,return_index=True);w=w[ix];print(A.shape)
out=open('field_words.txt','w')
for node in range(31):
 h=node/40
 W,m,C=data(h);a=[0,4,1,5,2,6,3,7];b=[1,m[0,0],m[4,0]]
 for p in range(3):
  for L in pairs:
   i,j=L[0];i=a[i];j=a[j];b.append(C[i,j,p,p]+m[i,p]*m[j,p])
 A1=np.zeros((len(b),1));A1[0,0]=1
 R=linprog(np.r_[np.zeros(len(w)),-1],A_eq=np.c_[A,A1],b_eq=b,method='highs-ds',options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10});print(h,W,R.success)
 if R.success:
  x=R.x[:-1]; k=x>1e-12;print(k.sum(),R.x[-1],np.max(abs(A[1:]@x-b[1:])))
  for r,mass in zip(w[k],x[k]): print(node,''.join(map(str,r)),round(mass*10**12),file=out)
 else: raise ValueError(h)
out.close()
