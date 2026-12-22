if not __debug__: raise RuntimeError('assertions required')
"""Python 3 + numpy; run from the source directory. Exact rational bounds and floating-point finite tests."""
from fractions import Fraction as F
from math import factorial, sqrt, tanh, hypot, atanh, cosh, log
import numpy as np
import csv

def bounds():
    # exp(z) enclosure by geometric tail. All arguments nonnegative, <= 4.
    def exp(z):
        assert 0 <= z <= 4
        s=sum(z**j/factorial(j) for j in range(33))
        return s,s+z**33/factorial(33)/(1-z/34)
    def th(z,i):
        e=exp(2*z)[i]; return (e-1)/(e+1)
    def ch(z,i):
        e=exp(z)[i];return (e+1/e)/2
    r2=F(141421356237,10**11); step=F(1,10**11)
    assert r2**2<2<(r2+step)**2
    g=2*(r2-1); G=g+2*step; r=F(21647844005,10**10); R=r+10*step
    assert r*r<4+g*g<4+G*G<R*R
    T=F(41,20); upper=th(R/T,1)
    assert upper*(G+2)/r-1<F(25,1000)
    assert th(r/T,0)*(g+2)/R-1>F(24,1000)
    assert 2*upper/r<F(725,1000) and th(G/T,1)<F(384,1000)
    assert g/(G+2)>F(292,1000)
    z=ch(R/T,1)/ch(g/T,0)
    assert z<exp(F(2,5))[0] and (z-1)/(z+1)<F(197,1000)
    x=F(197,1000); y=9*x*x; p=(1+x/(1-y))/2
    s=y*(3-y)/(4*(1-y)**2); q=F(35,1000)/(1-p);v=F(384,1000)+p*q
    assert p<F(652,1000) and s<F(547,1000) and q<F(101,1000) and v<F(451,1000)
    cap=F(547,1000)*F(101,1000)*F(285,1000)/(F(348,1000)*F(539,1000))**2
    assert cap<F(448,1000)
    l=F(99,100);err=F(725,1000)*(1/l-1)+F(193,2000)*(1/l**2-1)
    assert err<F(93,10000)
    print('rational certificate: p, S, q, v, conservative row cap, tag cost',*[float(k) for k in (p,s,q,v,cap,err)])

g=2*(sqrt(2)-1);R=hypot(2,g);tm=R/atanh(R/(2+g))
def phys(t):
    a=g/R*tanh(R/t); b=2/R*tanh(R/t);u=tanh(g/t); K=log(cosh(R/t)/cosh(g/t))/2
    return a,b,u,a+b-1,K

def match(W):
    # Split weighted time slots when necessary. Verify all inclusion marginals.
    m=len(W); slots=[(1.,frozenset(),())]
    for i in range(m):
        for j in range(i):
            todo=W[i,j]; new=[]
            for size,occ,pairs in slots:
                take=min(todo,size) if i not in occ and j not in occ else 0.
                if take>0:new.append((take,occ|{i,j},pairs+((i,j),)));todo-=take
                if size>take:new.append((size-take,occ,pairs))
            assert abs(todo)<1e-11;slots=new
    assert abs(sum(v for v,_,_ in slots)-1)<1e-10
    out=np.zeros_like(W)
    for size,occ,pairs in slots:
        assert len(occ)==2*len(pairs)
        for i,j in pairs:out[i,j]+=size;out[j,i]+=size
    assert np.max(abs(out-W))<1e-10
    return out,len(slots)

def check(name,V,edges,t,slack):
    a,b,u,d,K=phys(t);i,j=np.array(edges).T
    s=1.-2*((np.arange(2**V)[:,None]>>np.arange(V))%2)
    A=(1+s[:,i]*s[:,j])/2;P=np.exp(K*(2*A-1).sum(axis=1));P/=P.sum()
    p=P@A; q=(d+slack)/(1-p);v=u+p*q;D=((1-A).T*P)@(1-A)
    C=((A-p).T*P)@(A-p);np.fill_diagonal(C,0.)
    x=tanh(K);y=9*x*x
    assert min(C.flat)>-1e-11 and C.sum(1).max()<y*(3-y)/(4*(1-y)**2)
    assert np.max(p)<(1+x/(1-y))/2
    B=np.outer(u-a+q,u-a+q)-(u-a)**2; L=1-v-slack
    if slack:
        # Independent noisy copies per incidence, also where edges share a vertex.
        tag_dis=(1-.99**2*(2*A-1))/2
        tag_joint=(tag_dis.T*P)@tag_dis
        assert np.all(tag_joint>=np.outer(1-p,1-p)-1e-11)
        D=tag_joint
    W=B*C/(D*np.outer(L,L));assert W.sum(1).max()<.448
    W,slots=match(np.maximum(W,0))
    X=u+(a-u)*A;Z=b*(s[:,i]+s[:,j])/2;Y=v+(1-b-slack-v)*A
    diff=Y-X;xx=(Y.T*P)@Y-(X.T*P)@X-W*D*np.outer(L,L);np.fill_diagonal(xx,0.)
    err=max(abs(P@diff).max(),abs((s.T*P)@diff).max(),abs((Z.T*P)@diff).max(),abs(xx).max())
    assert err<1e-10
    for U,tar in [(X,p*d),(Y,-p*slack)]:
        assert np.max(abs(P@(A*(U-1)+Z*(s[:,i]+s[:,j])/2)-tar))<1e-10
    # Enumerate all local tags and pair signs; checks inverse channel for both components.
    if slack:
        l=.99
        for r in range(len(edges)):
            for si in (1,-1):
                for sj in (1,-1):
                    sums=np.zeros(2)
                    for ti in (1,-1):
                        for tj in (1,-1):
                            tx=v[r]-(u-a+q[r])*(1+ti*tj/l**2)/2;tz=b*(ti+tj)/(2*l)
                            assert abs(tx)+abs(tz)+(ti!=tj)*L[r]<.99931
                            sums+=(1+si*ti*l)*(1+sj*tj*l)/4*np.array([tx,tz])
                    assert np.allclose(sums,[v[r]-(u-a+q[r])*(1+si*sj)/2,b*(si+sj)/2])
    return [name,t,slack,min(p),max(p),d,min(p)*d,max(C.sum(1)),max(W.sum(1)),slots,err]

if __name__=='__main__':
    bounds();print('Tm',tm)
    torus=[(4*i+j,4*((i+di)%4)+(j+dj)%4) for i in range(4) for j in range(4) for di,dj in [(0,1),(1,0)]]
    graphs=[('square4',16,torus),('K44',8,[(i,j) for i in range(4) for j in range(4,8)]),('irregular',10,[(0,5),(0,6),(0,7),(0,8),(1,6),(1,5),(1,9),(2,8),(2,7),(3,9),(4,5)]),('tree',6,[(0,1),(0,2),(0,3),(0,4),(1,5)])]
    with open('checks.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('graph T slack p_min p_max excess witness_min covariance_row matching_row slots max_error'.split())
        for name,n,edges in graphs:
            for t in [2.05,2.1,2.14]:
                for slack in [0.,.01]:
                    row=check(name,n,edges,t,slack);w.writerow(row)
                    if t==2.05:print(row)
    print('24 finite tests passed.')
