if not __debug__: raise RuntimeError('assertions required')
"""Infinite TFIM certificate. Python 3, standard library; no LP or floating-point tests."""
from fractions import Fraction as Q
from collections import defaultdict
from math import factorial
from pathlib import Path

def det(a):
    # Fraction-free elimination, with exact divisibility checks.
    sign=prev=1
    for k in range(len(a)-1):
        if not a[k][k]:
            j=next((j for j in range(k+1,len(a)) if a[j][k]),None)
            if j is None:return 0
            a[j],a[k]=a[k],a[j];sign=-sign
        p=a[k][k]
        for i in range(k+1,len(a)):
            for j in range(k+1,len(a)):
                u=p*a[i][j]-a[i][k]*a[k][j]
                assert u%prev==0
                a[i][j]=u//prev
        prev=p
    return sign*a[-1][-1]

def exp_hi(x):
    return sum(x**j/factorial(j) for j in range(21))+x**21/factorial(21)/(1-x/22)

g=Q(1,2);T=Q(42,25);rho=Q(72,100);scale=10**12;err=Q(2,scale)
e=exp_hi(2*(1+g)/T);assert (e-1)/(e+1)<rho
# |tanh t| < 10 for |t|=1.3 (cos 1.3 > .2 and sinh 1.3 < 2).
x=Q(13,10);assert 1-x*x/2+x**4/24-x**6/720>Q(1,5) and exp_hi(x)<4
N=44;assert 10*Q(9,13)**(2*N+3)/(1-Q(9,13))<1/ Q(scale)
# tanh(t) = sum a_j t^(2j+1); y'=1-y^2.
a=[Q(1)];p={0:g/T,1:-1/T};f=defaultdict(Q)
for k in range(N+1):
    if k:a.append(-sum(a[j]*a[k-1-j] for j in range(k))/(2*k+1))
    q=defaultdict(Q)
    for i,v in p.items():
        f[i]+=a[k]*v
        q[i]+=v*(1+g*g)/T**2
        q[i-1]-=v*g/T**2;q[i+1]-=v*g/T**2
    p=q
F={k:round(v*scale) for k,v in f.items()};m=Q(F[0],scale)
assert m-err>Q('0.23614740') and m+err<Q('0.23614742')
# Exact multiset of Pauli words. Independent sign flips of Y and Z in each block.
rows=[]
for line in Path(__file__).with_name('blocks.txt').read_text().splitlines():
    w,u=line.split();assert len(w)==12 and set(w)<=set('012345') and int(u)>0
    rows.append(([[(-1)**int(b)*int(int(b)//2==j) for b in w] for j in range(3)],Q(int(u),scale)))
assert len(rows)==40 and sum(u for v,u in rows)==1
means=[sum(v[0][i]*u for v,u in rows) for i in range(12)]
s=Q('.998');alpha=Q('.96924');amp=Q('.75')
assert max(abs(m-s*x) for x in means)+err<Q('.001') and abs(m)+err+amp<Q('.99')
def cov(j,r):
    if r>=12:return Q(0)
    return s*s*sum(sum(u*v[j][i]*v[j][i+r] for v,u in rows)-(means[i]*means[i+r] if j==0 else 0) for i in range(12-r))/12
C={};res=[Q(0)]*3;part=[Q(0)]*3;out=[]
for r in range(1,30):
    C[r]=[Q(-F[r]*F[-r],scale**2)]+[Q(det([[-F[i-j+h] for j in range(r)] for i in range(r)]),scale**r) for h in (-1,1)]
    assert rho+r*err<1
    for j,v in enumerate(C[r]):
        d=abs(v-alpha*cov(j,r))+(3 if j==0 else r*r)*err
        if r<12:res[j]+=d
        else:part[j]+=d
    out.append([r,*map(float,C[r]),*[float(alpha*cov(j,r)) for j in range(3)]])
w=(1+g/2)*C[1][2]-(1+C[2][2]+g*C[1][1])/2
assert Q('.00792643')<w-5*err and w+5*err<Q('.00792645')
# Laurent coefficients bounded by 5*2^-r; determinants by rho^r.
assert (1+g*g+Q(5,2)*g)<T*T and exp_hi(Q(1))<3 and (g+2)*3/T<5
tail=Q(25,4**30)*Q(4,3)+2*rho**30/(1-rho)
S=sum(res)+sum(part)+tail
assert sum(res)<Q('.00001') and sum(part)<Q('.00085') and tail<Q('.00038') and S<Q('.00125')
assert 2*S/((1-alpha)*amp**2)<Q('.15')
print('m, w (centers)',float(m),float(w));print('short residual, intermediate, far upper bounds',float(sum(res)),float(sum(part)),float(tail));print('one-sided bound, matching row',float(S),float(2*S/((1-alpha)*amp**2)))
print('infinite chain rational checks passed')
if __name__=='__main__':
    import csv
    with open('chain.csv','w',newline='') as f:
        writer=csv.writer(f);writer.writerow('r Xc YY ZZ block_Xc block_YY block_ZZ'.split());writer.writerows(out)
# Uniform box: pointwise Lipschitz on the radial tanh map; Parseval for XX.
h=Q('.0001'); delta=h/(T-h)*(1+(1+g)/T); G=g+h
b=exp_hi(2*(1+G)/(T-h));assert (b-1)/(b+1)<rho
assert delta<Q('.000114') and m+err+delta+amp<Q('.99')
Sbox=S+delta*(rho+2/(1-rho)**2)
assert 2*Sbox/((1-alpha)*amp**2)<Q('.49')
assert w-5*err-(1+G+rho)*delta-h>Q('.0075')
print('box: row bound, w lower',float(2*Sbox/((1-alpha)*amp**2)),float(w-5*err-(1+G+rho)*delta-h))
# Degree-12 interpolation on symmetric time nodes.
k=6;step=Q('.22')
cs=[Q(4*(-1)**(i+1)*factorial(k)**2,i**2*factorial(k+i)*factorial(k-i)) for i in range(1,k+1)]
E=Q(2*factorial(k)**2*6**(2*k+2),factorial(2*k+2))*step**(2*k)
assert E<Q('.012') and sum(map(abs,cs))<Q('4.1') and (16*(w-5*err)-E)*step**2/sum(map(abs,cs))>Q('.00135')
print('time contrast score bound',float((16*(w-5*err)-E)*step**2/sum(map(abs,cs))))
