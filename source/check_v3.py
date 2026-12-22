if not __debug__: raise RuntimeError('assertions required')
"""Certificates for the torus, operator checks, data for the two figures. Python 3 + numpy."""
from fractions import Fraction as F
from math import factorial, pi, log, tanh, exp, ceil, sqrt
import numpy as np
import csv
from verify import phys,g,R,tm,match

def trails(L):
    # First hit at target; vertices may recur. Count all crossed-edge trails.
    A=(0,0); B=(1,0); used={frozenset([A,B])}; out=[0]*14
    def walk(i,k):
        if i==B:out[k]+=1;return
        r=abs(i[0]-1); z=i[1]
        if k+min(r,L-r)+min(z,L-z)>13:return
        for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
            j=((i[0]+dx)%L,(i[1]+dy)%L);e=frozenset([i,j])
            if e not in used:
                used.add(e);walk(j,k+1);used.remove(e)
    walk(A,0);return out[3::2]

def certificate():
    counts=[trails(L) for L in range(4,17,2)]
    print('trails L=4:2:16',counts)
    ns=list(map(max,zip(*counts)));assert ns==[3,24,192,984,5364,33578]
    def ex(z,k):
        assert 0<=z<=4
        return sum(z**i/factorial(i) for i in range(33))+k*z**33/factorial(33)/(1-z/34)
    def th(z,k):
        w=ex(2*z,k);return (w-1)/(w+1)
    def ch(z,k):
        w=ex(z,k);return (w+1/w)/2
    s=F('1.41421356237');eps=F('0.00000000001');assert s*s<2<(s+eps)**2
    gl=2*(s-1);gu=gl+2*eps;rl=F('2.1647844005');ru=rl+10*eps
    assert rl**2<4+gl**2<4+gu**2<ru**2
    T=F('1.9');u=th(gu/T,1);b=2*th(ru/T,1)/rl
    assert u<F('.411') and b<F('.753') and u-gl*th(rl/T,0)/ru<F('.099')
    assert (gu+2)*th(ru/T,1)/rl-1<F('.064')
    ratio=ch(ru/T,1)/ch(gl/T,0);x=F('.2221');y=9*x*x
    assert ratio<ex(F('.452'),0) and (ratio-1)/(ratio+1)<x and ch(F('1.024'),0)>ex(F('.452'),1)
    r=sum(n*x**(2*i+3) for i,n in enumerate(ns))+x*y**7/(1-y)
    D=sum(n*(2*i+3)*x**(2*i+2) for i,n in enumerate(ns))+y**7*(15-13*y)/(1-y)**2
    p=(1+(x+r)/(1+x*r))/2;assert p<F('.637') and D/4<F('.269')
    q=F('.065')/F('.363');v=F('.411')+F('.637')*F('.180');assert q<F('.180') and 1-v-F('.001')>F('.473')
    row=F('.269')*F('.180')*F('.378')/(F('.363')*F('.473'))**2
    l=F('.9995');error=F('.753')*(1/l-1)+F('.279')/2*(1/l**2-1)
    assert row<F('.621') and error<F('.000517')
    print('certified upper bounds: p, S, row, tag error',*[float(j) for j in (p,D/4,row,error)])

def matrices():
    I=np.eye(2);X=I[::-1];Z=np.diag([1.,-1.]);Y=1j*X@Z
    def op(a,b,c):return np.kron(a,np.kron(b,c))
    A=(np.eye(8)+op(Z,Z,I))/2;P=(op(Z,I,Z)+op(I,Z,Z))/2;Q=(op(Z,I,Y)+op(I,Z,Y))/2
    U=(op(Y,I,Y)+op(I,Y,Y))/2;AX=A@op(I,I,X);W=AX+P-A
    def test(B):assert np.max(np.abs(B))<3e-13
    for h in [0.,.1,-.67]:
        H=-2*P-g*op(I,I,X)-h*(op(X,I,I)+op(I,X,I))
        Qp=1j*(H@Q-Q@H);M=(1+g/2)*P-A-h/2*U
        test(W-M+Qp/4)
        if h==0:
            test(1j*(H@Qp-Qp@H)+4*R**2*Q)
            Xd=op(I,I,X);test(1j*(H@Xd-Xd@H)-4*Q)
            ev,V=np.linalg.eigh(H)
            for t in [0,.27,pi/(4*R),pi/(2*R),1.4]:
                E=(V*np.exp(-1j*t*ev))@V.T.conj()
                test(E.conj().T@Q@E-Q*np.cos(2*R*t)-Qp*np.sin(2*R*t)/(2*R))
                delta=E.conj().T@Xd@E-Xd
                test(delta-2*Q*np.sin(2*R*t)/R-2*(M-W)*(1-np.cos(2*R*t))*2/R**2)
                if t==pi/(2*R):test(W-M+R**2*delta/8)
    print('operator commutator and finite-time tests passed')

def entropy(x,z=0):
    r=min(1.,np.hypot(x,z));return sum(-q*log(q) for q in [(1+r)/2,(1-r)/2] if q>0)

def root(f):
    l=1.;r=2.
    for _ in range(60):
        t=(l+r)/2
        if f(t)>0:l=t
        else:r=t
    return (l+r)/2

def tree(t):
    a,b,u,d,K=phys(t);p=(1+tanh(K))/2
    return p*d-(1-p)*(1-u)

def square():
    print('T2(tree), Tc, Tm, t*',root(tree),root(lambda t:2*phys(t)[4]-log(1+sqrt(2))),tm,pi/(4*R))
    i,j=np.array([(4*r+c,4*((r+y)%4)+(c+x)%4) for r in range(4) for c in range(4) for y,x in [(1,0),(0,1)]]).T
    s=1.-2*((np.arange(2**16)[:,None]>>np.arange(16))%2);A=(1+s[:,i]*s[:,j])/2;tot=(2*A-1).sum(axis=1)
    vals,N=np.unique(tot,return_counts=True)
    def prob(K):
        w=N*np.exp(K*vals);return (1+vals@w/w.sum()/32)/2
    with open('square.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('T p d pair triple slope Qstar Xhalf Xbulk Xwall Xwall_free local_cost'.split())
        for T in [*np.arange(110,215)/100,tm]:
            a,b,u,d,K=phys(T);p=prob(K);v=u+p*d/(1-p)
            loss=p*(entropy(a,b)-entropy(1-b,b))+(1-p)*(entropy(u)-entropy(v)) if v<=1 else ''
            w.writerow([T,p,d,p*d-(1-p)*(1-u),p*d,4*p*d,2*p*d/R,8*p*d/R**2,a,u,v,loss])
    for T in [1.90,1.95,2.05,2.14]:
        a,b,u,d,K=phys(T);P=np.exp(K*tot);P/=P.sum();p=prob(K);C=((A-p).T*P)@(A-p);np.fill_diagonal(C,0)
        for pad in [0.,.001]:
            q=(d+pad)/(1-p);v=u+p*q;L=1-v-pad;B=q*(2*(u-a)+q)
            X=u+(a-u)*A;Xp=X+q*(p-A);Z=b*(s[:,i]+s[:,j])/2
            wall=(1-(.9995**2 if pad else 1)*(2*A-1))/2;D=(wall.T*P)@wall
            weights=B*C/(D*L**2);assert weights.sum(1).max()<.621
            weights,_=match(np.maximum(weights,0));diff=Xp-X
            xx=(Xp.T*P)@Xp-(X.T*P)@X-weights*D*L**2;np.fill_diagonal(xx,0.)
            err=max(np.max(abs(z)) for z in [P@diff,(s.T*P)@diff,(Z.T*P)@diff,xx]);assert err<1e-10
            print('T, pad, p, W, Q*, row, residual', T,pad,p,p*d,2*p*d/R,weights.sum(1).max(),err)
        if T==1.9:print('aligned tests for Hoeffding 1%',ceil(32*log(100)/d**2))
    for row in csv.DictReader(open('entropy.csv')):
        t=float(row['T']);a,b,u,d,K=phys(t);x=tanh(K);p=(1+(x+x**3)/(1+x**4))/2;v=u+p*d/(1-p)
        loc=p*(entropy(a,b)-entropy(1-b,b))+(1-p)*(entropy(u)-entropy(v))
        cov=((x*x+x*x)/(1+x**4)-(2*p-1)**2)/4;B=(v-1+b)**2-(u-a)**2
        assert float(row['trial_cost_per_edge'])+1e-14>=loc+(B*cov)**2/4>=p*d*d/(2*(1-p))-1e-14
    print('cycle entropy comparison passed')
if __name__=='__main__':certificate();matrices();square()
