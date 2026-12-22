"""Floating diagnostic, not a thermodynamic threshold. Exact configuration enumeration."""
import numpy as np
from verify import phys
if not __debug__: raise RuntimeError('assertions required')
i,j=np.array([(4*r+c,4*((r+y)%4)+(c+x)%4) for r in range(4) for c in range(4) for y,x in [(1,0),(0,1)]]).T
s=1.-2*((np.arange(2**16)[:,None]>>np.arange(16))%2);A=(1+s[:,i]*s[:,j])/2;tot=(2*A-1).sum(axis=1)
v,n=np.unique(tot,return_counts=True)
b=np.stack([(A[tot==k,0,None]*A[tot==k,1:]).sum(axis=0) for k in v])
def row(T):
 a,_,u,d,K=phys(T);w=np.exp(K*v);p=(1+v@(w*n)/(w@n)/32)/2
 C=w@b/(w@n)-p*p;q=d/(1-p);L=1-u-p*q
 assert L>0
 return q*(2*(u-a)+q)*sum(C/((1-p)**2+C))/L**2
lo,hi=1.8,1.90
assert row(lo)>2/3>row(hi) and abs(row(hi)-.37300538445)<1e-8
for k in range(38):
 t=(lo+hi)/2
 if row(t)>2/3:lo=t
 else:hi=t
print('4x4 zero-slack matching row crosses 2/3 near',lo,hi,'row at 1.90',row(1.9))
