if not __debug__: raise RuntimeError('assertions required')
"""Independent dense Pauli matrices for the ring and open-chain SVD for the bulk."""
from functools import reduce
from itertools import combinations,product
import numpy as np
from pathlib import Path
import csv
I=np.eye(2); X=I[::-1];Z=np.diag([1.,-1.]);Y=1j*X@Z
P=[X,Y,Z]
def op(n,*paulis):
    return reduce(np.kron,[dict(paulis).get(i,I) for i in range(n)])
def av(rho,A):return np.einsum('ij,ji->',rho,A).real
def dense(n,g,T,ring):
    H=-sum(op(n,(i,Z),((i+1)%n,Z)) for i in range(n-1+int(ring)))-g*sum(op(n,(i,X)) for i in range(n))
    e,U=np.linalg.eigh(H);p=np.exp(-e/T);rho=(U*(p/p.sum()))@U.T
    return rho

def check_ring():
    rho=dense(8,.8,2.,True);rows=Path('certificate.log').read_text().splitlines()[1:];assert len(rows)==14
    approx=np.zeros_like(rho,dtype=complex)
    for row in rows:
        word,p=row.split();a=[(I+(-1)**int(x)*P[int(x)//2])/2 for x in word]
        for i in range(8):
            R=reduce(np.kron,a[i:]+a[:i]).real
            approx+=(R+R[::-1,::-1])*float(p)/16
    dif=rho-approx;err=[]
    for k in (1,2):
        for sites in combinations(range(8),k):
            for paulis in product(P,repeat=k):err.append(abs(av(dif,op(8,*zip(sites,paulis)))))
    W=(op(8,(1,X))+op(8,(0,Z),(1,X),(2,Z))-np.eye(256)-op(8,(0,Z),(2,Z))+op(8,(0,Z),(1,Z))+op(8,(1,Z),(2,Z)))/2
    assert len(err)==276 and max(err)<1e-12 and abs(av(rho,W)-.007928414618607)<1e-12 and av(approx,W)<=1e-12
    print('ring all 276 moments, max error',max(err),'direct W thermal/free',av(rho,W),av(approx,W))

def open_matrix(n):
    u,d,v=np.linalg.svd(.5*np.eye(n)-np.eye(n,k=-1));return (u*np.tanh(d/1.68))@v

def corr(F,i,r):
    j=i+r
    return [-F[i,j]*F[j,i],np.linalg.det(-F[i:j,i+1:j+1]),np.linalg.det(-F[i+1:j+1,i:j])]
F=open_matrix(7);rho=dense(7,.5,1.68,False)
for i,j in combinations(range(7),2):
    measured=np.array([av(rho,op(7,(i,a),(j,a))) for a in P]);measured[0]-=av(rho,op(7,(i,X)))*av(rho,op(7,(j,X)))
    assert np.max(abs(measured-corr(F,i,j-i)))<2e-13
F=open_matrix(180);data=np.loadtxt('chain.csv',skiprows=1,delimiter=',');diff=np.array([corr(F,73,r) for r in range(1,30)])-data[:,1:4]
assert abs(diff).max()<2e-12 and abs(F[73,73]-.236147408302)<1e-12
print('7-spin open ED and 180-site open-chain bulk check passed; max discrepancy',abs(diff).max())
check_ring()
# Dense signed irregular star, including noncommuting neighbor fields.
n=5;xs,ys,zs=[[op(n,(j,a)) for j in range(n)] for a in P];g=[.5,-.1,.18,.21,.3];J={(0,1):1,(0,2):-.75,(0,3):.5,(2,4):.3,(1,3):-.4}
H=-sum(g[j]*xs[j] for j in range(n))-sum(c*zs[i]@zs[j] for (i,j),c in J.items());B=sum(J[0,j]*zs[j] for j in [1,2,3]);L=.25
V=B@B@(xs[0]-np.eye(32))+L*B@zs[0];N=(g[0]+L)*B@zs[0]-B@B-sum(J[0,j]*g[j]*ys[j]@ys[0] for j in [1,2,3]);D=H@xs[0]-xs[0]@H
assert abs(N+(H@D-D@H)/4-V).max()<1e-13
print('signed irregular graph torque check passed')
