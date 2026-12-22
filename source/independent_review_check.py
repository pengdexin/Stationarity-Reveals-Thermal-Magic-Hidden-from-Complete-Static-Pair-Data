if not __debug__: raise RuntimeError('assertions required')
"""Independent formula checks (no imports of author scripts)."""
import numpy as np
from math import sqrt, tanh, cosh, pi, log, atanh

g = 2*(sqrt(2)-1); R = sqrt(4+g**2)
print(f"g={g!r} R={R!r}")

def abc(T):
    a=g/R*tanh(R/T); b=2/R*tanh(R/T); u=tanh(g/T); d=a+b-1
    K=.5*log(cosh(R/T)/cosh(g/T)); return a,b,u,d,K

Tm = R/atanh(R/(g+2))
print(f"Tm = {Tm!r}  (g+2)tanh(R/Tm)/R = {(g+2)*tanh(R/Tm)/R!r}")
lo,hi=1.0,1.5
for _ in range(100):
    mid=(lo+hi)/2
    if 2*.5*log(cosh(R/mid)/cosh(g/mid)) > log(1+sqrt(2)): lo=mid
    else: hi=mid
Tc=(lo+hi)/2
print(f"Tc = {Tc!r}")
def f2(T):
    e2K=cosh(R/T)/cosh(g/T); a,b,u,d,K=abc(T); return e2K*d-(1-u)
lo,hi=1.3,1.4
for _ in range(100):
    mid=(lo+hi)/2
    if f2(mid)>0: lo=mid
    else: hi=mid
T2=(lo+hi)/2
print(f"T2 = {T2!r}   e2K*d = {cosh(R/T2)/cosh(g/T2)*abc(T2)[3]!r}  1-u = {1-abc(T2)[2]!r}")
print(f"tpi = pi/(2R) = {pi/(2*R)!r}  tq = {pi/(4*R)!r}")
viol=[T for T in np.linspace(1.90,Tm,400) if abc(T)[2]<abc(T)[0]]
print("u>=a violations:",len(viol))

# ---- operator identities on the 3-site block (endpoints + decorating spin) ----
I=np.eye(2); X=np.array([[0,1],[1,0]]); Y=np.array([[0,-1j],[1j,0]]); Z=np.diag([1.,-1.])
Zi,Zj,Ze=np.kron(Z,np.kron(I,I)),np.kron(I,np.kron(Z,I)),np.kron(I,np.kron(I,Z))
Xi,Xj,Xe=np.kron(X,np.kron(I,I)),np.kron(I,np.kron(X,I)),np.kron(I,np.kron(I,X))
Yi,Yj,Ye=np.kron(Y,np.kron(I,I)),np.kron(I,np.kron(Y,I)),np.kron(I,np.kron(I,Y))
S=(Zi+Zj)/2; A=S@S; P=S@Ze; Q=S@Ye; U=(Yi+Yj)@Ye/2
AX=A@Xe; W=AX+P-A
for h in [0.0,0.1,-0.67]:
    H=-2*P-g*Xe-h*(Xi+Xj)
    Qdot=1j*(H@Q-Q@H); M=(1+g/2)*P-A-h/2*U
    assert np.abs(W-M+Qdot/4).max()<1e-12, "torque identity"
    assert np.abs(1j*(H@Xe-Xe@H)-4*Q).max()<1e-12
    assert np.abs(1j*(H@Ye-Ye@H)-(2*g*Ze-4*S@Xe)).max()<1e-12
H0=-2*P-g*Xe
Qdot=1j*(H0@Q-Q@H0)
M=(1+g/2)*P-A   # h=0
assert np.abs(1j*(H0@Qdot-Qdot@H0)+4*R**2*Q).max()<1e-12, "Qdd=-4R^2 Q"
ev,V=np.linalg.eigh(H0)
for t in [pi/(4*R),pi/(2*R),0.7]:
    E=(V*np.exp(-1j*t*ev))@V.T.conj()
    dX=E.conj().T@Xe@E-Xe
    pred=2*Q*np.sin(2*R*t)/R+4*(M-W)*(1-np.cos(2*R*t))/R**2
    assert np.abs(dX-pred).max()<1e-12, "finite-time formula"
    if abs(t-pi/(2*R))<1e-9:
        assert np.abs(W-M+R**2*dX/8).max()<1e-12, "half-period identity"
print("operator identities: OK")

# ---- exact enumeration of the 4x4 vertex torus ----
side=4; nv=side*side
edges=[]
for r in range(side):
    for c in range(side):
        i=r*side+c
        edges.append((i,r*side+(c+1)%side))
        edges.append((i,((r+1)%side)*side+c))
m=len(edges)
print("torus: vertices",nv,"edges",m)
idx=np.arange(2**nv)
ss=1-2*((idx[:,None]>>np.arange(nv))%2)   # (2^16, 16)
tot=np.zeros(2**nv)
for (i,j) in edges: tot+=ss[:,i]*ss[:,j]
def stats(T):
    a,b,u,d,K=abc(T)
    w=np.exp(K*tot); P=w/w.sum()
    p=(1+(P*tot).sum()/m)/2
    v=u+p*d/(1-p)
    return p,d,v
for T in [1.90,1.95,2.05,2.14]:
    p,d,v=stats(T)
    a,b,u,_,K=abc(T)
    print(f"T={T}: p={p:.8f} d={d:.8f} pd={p*d:.8f} a={a:.6f} b={b:.6f} u={u:.6f} v={v:.6f}")
    print(f"    Be mean = {p*d-(1-p)*(1-u):.6f}   dX@tpi = {8*p*d/R**2:.6f}   Q@tq = {2*p*d/R:.6f}")
# covariance sum for a fixed edge e0=(0,0)-(1,0): edge index 0
# E[A0 Af] = (1/4)(1+E[s0s1]+E[s0s1 sksl]... ) need 4-point; do exact via marginal over 16 spins (too big to do all pairs exactly 2^16 x 32? fine vectorized)
i0,j0=edges[0]
e0=(1+ss[:,i0]*ss[:,j0])/2
for T in [1.90]:
    a,b,u,d,K=abc(T)
    w=np.exp(K*tot); Pw=w/w.sum()
    A0=(1+ss[:,i0]*ss[:,j0])/2
    covsum=0.0
    for (i,j) in edges[1:]:
        Af=(1+ss[:,i]*ss[:,j])/2
        covsum+=(Pw*A0*Af).sum()-(Pw*A0).sum()*(Pw*Af).sum()
    print("exact sum_{f!=e} Cef at T=1.90 (edge (0,0)-(1,0)) =", round(covsum,6))
# Hoeffding
a,b,u,d,K=abc(1.90)
print("Hoeffding aligned count =",int(np.ceil(32*log(100)/d**2)))
print("4 tanh K =",4*tanh(K)," < .889:",4*tanh(K)<.889)
print("(coshK)^-2N, N=16 =",cosh(K)**(-32))
Pw=np.exp(K*tot); Pw/=Pw.sum()
print("actual P(#aligned<16) on 4x4 at 1.90 =",Pw[tot<0].sum())
# entropy local cost check
def h2(x): return 0.0 if x<=0 or x>=1 else -x*log(x)-(1-x)*log(1-x)
def sent(x,z=0):
    r=min(1.0,np.hypot(x,z)); return h2((1-r)/2)
for T in [1.90,2.00,2.10]:
    a,b,u,d,K=abc(T); p,d,v=stats(T)
    L=p*(sent(a,b)-sent(1-b,b))+(1-p)*(sent(u)-sent(v))
    lb=p*d*d/(2*(1-p))
    print(f"T={T}: L^ent={L:.6f} >= p d^2/(2(1-p)) = {lb:.6f} ? {L>=lb}")
# Steane formulas
def fz(z): return (7*z**3+8*z**7)/(1+14*z**4)
d=abc(1.90)[3]
z0=(1+d)/2
print("z0=(1+d)/2 =",z0," acceptance (1+14z^4)/64 =",(1+14*z0**4)/64)
for z in [0.51,0.6,0.65,0.7]:
    print(f"  f({z})={fz(z):.6f}  f-z={fz(z)-z:+.6f}")
print("dashed line error% at z=1/2:",(1-1/sqrt(2))/2*100)
print("input error% at T=1.90:",(1-(1+d)/sqrt(2))/2*100)
assert abs(Pw[tot<0].sum()-.042325747497588655)<1e-12
assert abs(d-.06380167)<1e-8 and .1238<(1-(1+d)/sqrt(2))/2<.1240
print('independent temperature and shortage checks passed')
