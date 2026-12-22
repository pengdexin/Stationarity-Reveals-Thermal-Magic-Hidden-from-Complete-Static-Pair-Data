if not __debug__: raise RuntimeError('assertions required')
"""Independent 3-spin stabilizer enumeration and 5-spin tree Gibbs test; NumPy only."""
import itertools as it
import numpy as np
from functools import reduce
I=np.eye(2); X=I[::-1]; Z=np.diag([1.,-1.]); Y=1j*X@Z
pauli=[I,X,Y,Z];g=2*(np.sqrt(2)-1);R=np.hypot(g,2)
def tensor(*a):return reduce(np.kron,a)
def evolve(H,t):
    a,U=np.linalg.eigh(H);return (U*np.exp(-1j*t*a))@U.conj().T
def stab():
    # Binary label per Pauli; XOR ignores phases. Enumerate commuting 3-spaces.
    labels=list(it.product(range(4),repeat=3));P=np.array([tensor(*(pauli[j] for j in i)) for i in labels]);D=P[0]
    comm=np.array([[sum(a!=b and a*b!=0 for a,b in zip(i,j))%2==0 for i in labels] for j in labels])
    groups={}
    for a,b,c in it.combinations(range(1,64),3):
        if c==a^b or not (comm[a,b] and comm[a,c] and comm[b,c]):continue
        groups.setdefault(tuple(sorted([a,b,c,a^b,b^c,a^c,a^b^c])),(a,b,c))
    assert len(groups)==135
    rho=np.array([(D+i*P[a])@(D+j*P[b])@(D+k*P[c])/8 for a,b,c in groups.values() for i,j,k in it.product([-1,1],repeat=3)])
    assert rho.shape==(1080,8,8) and np.allclose(rho@rho,rho) and np.allclose(np.trace(rho,axis1=1,axis2=2),1)
    def ev(A):return np.einsum('bij,ji->b',rho,A).real
    s=(tensor(Z,I,I)+tensor(I,Z,I))/2;x=tensor(I,I,X);p=s@tensor(I,I,Z);a=s@s
    W=a@x+p-a;M=(1+g/2)*p-a;H=-2*p-g*x
    U=evolve(H,np.pi/(2*R));change=U.conj().T@x@U-x
    V=evolve(-2*p,np.pi/4)
    assert np.max(abs(V.conj().T@x@V+tensor(Z,Z,X)))<1e-13
    assert max(ev(W))==0 and max(ev(x+tensor(Z,I,Z)-D))==0
    assert np.max(abs(ev(M)-R**2*ev(change)/8-ev(W)))<1e-13
    print('1080 pure stabilizers; max W',max(ev(W)),'saturating',sum(ev(W)==0),'Clifford probe passed')
    rng=np.random.default_rng(225)
    for h in (0.,-.1,.15):
        total=H-h*(tensor(X,I,I)+tensor(I,X,I));t=np.pi/(2*R);u=evolve(total,t)
        assert np.linalg.norm(u.conj().T@x@u-x-change,2)<4*abs(h)*t+1e-12
        for _ in range(16):
            r=rng.normal(size=(8,8))+1j*rng.normal(size=(8,8));r=r@r.conj().T;r/=np.trace(r)
            acc=-total@total@x+2*total@x@total-x@total@total
            assert abs(np.trace(r@(W-M+h*(tensor(Y,I,Y)+tensor(I,Y,Y))/4+acc/16)))<1e-12
    print('48 mixed-state curvature and 3 residual-field norm checks passed')
def S(r):
    w=np.linalg.eigvalsh(r);assert min(w)>-1e-12;w=w[w>1e-15];return -w@np.log(w)
def local(x,z):return (I+x*X+z*Z)/2
def tree(T):
    def on(i,p):return tensor(*(p if k==i else I for k in range(5)))
    zz=[on(i,Z) for i in range(5)];xx=[on(i,X) for i in range(5)]
    H=-sum((zz[i]+zz[i+1])@zz[3+i]+g*xx[3+i] for i in range(2));ev,U=np.linalg.eigh(H);w=np.exp(-ev/T);thermal=(U*(w/sum(w)))@U.T
    p=np.cosh(R/T)/(np.cosh(g/T)+np.cosh(R/T));a,b=np.tanh(R/T)*np.array([g,2])/R;u=np.tanh(g/T);v=u+p*(a+b-1)/(1-p)
    assert 0<v<1
    tau=np.zeros_like(H)
    for s in it.product([-1,1],repeat=3):
        weight=.5;factors=[local(0,j) for j in s]
        for i in range(2):
            if s[i]==s[i+1]:factors.append(local(1-b,b*s[i]));weight*=p
            else:factors.append(local(v,0));weight*=1-p
        tau+=weight*tensor(*factors)
    err=max(abs(np.trace((tau-thermal)@on(i,O)@on(j,Q))) for i,j in it.combinations(range(5),2) for O,Q in it.product(pauli,repeat=2))
    loss=p*(S(local(a,b))-S(local(1-b,b)))+(1-p)*(S(local(u,0))-S(local(v,0)))
    assert err<1e-12 and abs(S(thermal)-S(tau)-2*loss)<1e-12
    print('5-spin tree T, pair residual, cost/edge:',T,err,loss)
if __name__=='__main__':
    stab()
    for T in (1.35,1.6,1.9,2.14):tree(T)
