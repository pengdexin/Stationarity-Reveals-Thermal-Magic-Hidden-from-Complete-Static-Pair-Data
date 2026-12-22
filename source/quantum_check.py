if not __debug__: raise RuntimeError('assertions required')
"""Eight-spin ED, small-ring entropy bounds and Steane projector tests. Requires NumPy."""
import csv
from itertools import product
import numpy as np
from verify import phys, g, match
T=2.05
idx=np.arange(256); zz=1-2*((idx[:,None]>>np.arange(8))%2)

def obs(rho,ops):
    j=idx.copy();c=np.ones(256,complex)
    for i,u in ops:
        if u in 'XY':j^=1<<i
        if u in 'ZY':c*=zz[:,i]
        if u=='Y':c*=1j
    return (rho[idx,j]*c).sum().real

def data(h):
    H=np.diag(-(zz[:,4:]*(zz[:,:4]+np.roll(zz[:,:4],-1,axis=1))).sum(1).astype(float))
    for i in range(8):H[idx,idx^(1<<i)]=-h if i<4 else -g
    E,U=np.linalg.eigh(H);p=np.exp(-E/T);p/=p.sum();rho=(U*p)@U.T
    m=np.array([[obs(rho,[(i,u)]) for u in 'XYZ'] for i in range(8)])
    C=np.zeros((8,8,3,3))
    for i in range(8):
        for j in range(i):
            C[i,j]=np.array([[obs(rho,[(i,u),(j,v)]) for v in 'XYZ'] for u in 'XYZ'])-np.outer(m[i],m[j]);C[j,i]=C[i,j].T
    W=(m[4,0]+obs(rho,[(0,'Z'),(1,'Z'),(4,'X')])-1-obs(rho,[(0,'Z'),(1,'Z')])+obs(rho,[(0,'Z'),(4,'Z')])+obs(rho,[(1,'Z'),(4,'Z')]))/2
    P=(C[0,4,2,2]+C[1,4,2,2])/2;U=(C[0,4,1,1]+C[1,4,1,1])/2
    assert abs(W-((1+g/2)*P-(1+C[0,1,2,2])/2-h*U/2))<1e-11
    return W,m,C

I=np.eye(2);X=I[::-1];Z=np.diag([1.,-1.])
def local(x,z):return (I+x*X+z*Z)/2
def entropy(A):
    ev=np.linalg.eigvalsh(A);assert ev.min()>-1e-12
    ev=ev[ev>0];return -ev@np.log(ev)
def entropy_check(t):
    # Enumerate all four-cycle signs and the entire matching distribution.
    a,b,u,d,K=phys(t);s=zz[:16,:4];sj=np.roll(s,-1,axis=1);A=(1+s*sj)/2
    P=np.exp(K*(2*A-1).sum(1));P/=P.sum();p=(P@A)[0];q=d/(1-p);v=u+p*q
    C=((A-p).T*P)@(A-p);np.fill_diagonal(C,0);D=((1-A).T*P)@(1-A)
    L=(1-v)*np.sqrt(d/.025);W=q*(2*(u-a)+q)*C/(L**2*D)
    assert W.sum(1).max()<.448 and W.min()>-1e-12
    # The ring has small enough total weight for at most one pair at a time.
    assert W.sum()/2<1
    loss=0.
    for k in range(16):
        def tensor(a):
            out=np.ones((1,1))
            for z in a:out=np.kron(out,z)
            return out
        orig=[];new=[]
        for j in range(4):
            z=b*(s[k,j]+sj[k,j])/2
            orig.append(local(a if A[k,j] else u,z));new.append(local(1-b if A[k,j] else v,z))
        test=tensor(new)
        for i in range(4):
            for j in range(i):
                if A[k,i]+A[k,j]==0:
                    R=new.copy();R[i]=R[j]=X/2;test-=W[i,j]*L**2*tensor(R)
        loss+=P[k]*(entropy(tensor(orig))-entropy(test))
    assert loss/4>=p*d*d/4-1e-14
    return t,d,p*d*d/4,loss/4,loss/(4*d*d)

def steane():
    words=[np.array([bin(k&j).count('1')%2 for j in range(1,8)]) for k in range(8)]
    ket=np.zeros((128,2))
    for w in words:
        j=int(w@(2**np.arange(7)));ket[j,0]=ket[127-j,1]=1/np.sqrt(8)
    for z in [.5,.505,.59,1/np.sqrt(2)]:
        rho=np.ones((1,1))
        for _ in range(7):rho=np.kron(rho,local(z,z))
        out=ket.T@rho@ket;f=(7*z**3+8*z**7)/(1+14*z**4)
        assert np.max(abs(out-(1+14*z**4)*local(f,f)/64))<1e-14
if __name__=='__main__':
    steane();W0,m0,C0=data(0);a,b,u,d,K=phys(T);x=np.tanh(K)
    assert abs(W0-d*(1+(x+x**3)/(1+x**4))/2)<1e-12
    with open('field.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['h','W','X_vertex','YY_vertex_decoration','max_connected_change_rowsum'])
        for h in [0,.0015,.01,.05,.1,.25,.5,1]:
            W,m,C=data(h);w.writerow([h,W,m[0,0],C[0,4,1,1],abs(C-C0).sum((1,2,3)).max()])
    with open('entropy.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['T','d','lower_per_edge','trial_cost_per_edge','trial_over_d_squared'])
        for t in [2.05,2.1,2.13,2.14,2.145,2.1453]:w.writerow(entropy_check(t))
    print('8-spin ED, entropy and Steane checks passed')
