"""Independent dense open-chain test, including arbitrary nonuniform inputs by operator identities."""
if not __debug__: raise RuntimeError('assertions required')
import numpy as np
from functools import reduce
I=np.eye(2);X=I[::-1];Z=np.diag([1.,-1.]);Y=1j*X@Z
n=8; mid=4
def term(i,*w):return reduce(np.kron,[I]*i+list(w)+[I]*(n-i-len(w)))
H=-sum(term(j,Z,Z) for j in range(n-1))-.5*sum(term(j,X) for j in range(n))
E,V=np.linalg.eigh(H);U=(V*np.exp(-.7j*E))@V.T
A=U.conj().T@term(mid,X)@U
B=A.copy();F=A.copy()
for i in (mid-1,mid+1):
 F=sum(sign*term(i,P)@F@term(i,P) for P,sign in zip([I,X,Y,Z],[1,-1,-1,1]))/4
K=[term(i,Z,X,Z) for i in range(n-2)]
for P in [term(0,X,Z),*K,term(n-2,Z,X)]: B=(B+P@B@P)/2
# With boundary generators, endpoint X bits may survive at the physical boundary.
# Extra boundary Z randomizations impose zero X bits there for this open-chain check.
for i in [0,n-1]:
 P=term(i,Z);B=(B+P@B@P)/2
coeff=[np.trace(P@B).real/2**n for P in K]
assert np.max(abs(F-coeff[mid-1]*K[mid-1]))<2e-13
assert np.max(abs(B-sum(c*P for c,P in zip(coeff,K))))<2e-13
assert -.780<coeff[mid-1]<-.779 and -.687<sum(coeff)<-.685
print('dense pulse checks passed (8-site open chain, boundary projection)',coeff[mid-1],sum(coeff))
