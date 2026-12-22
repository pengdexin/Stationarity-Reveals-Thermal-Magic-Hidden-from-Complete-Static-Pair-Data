"""Alternating ring, T=41/20, 0<=h<=3/4. Rational verification; no LP or ED."""
from fractions import Fraction as Q
from itertools import combinations
from math import factorial
from pathlib import Path
if not __debug__: raise RuntimeError('requires assertions')
D=10**8; G=82842712; T=Q(41,20); N=47
assert (G+2*D)**2<8*D**2<(G+1+2*D)**2
B=4/T
assert (8+4*Q(G+1,D)+3)/T<7
exp_err=Q(7**(N+1),factorial(N+1))/(1-Q(7,N+2))
assert exp_err<Q(1,10**18)
err=2*exp_err+2*B/D
sites=range(8);idx=range(256);pairs=list(combinations(sites,2))
z=[[1-2*((i>>j)&1) for j in sites] for i in idx]
diag=[D*sum(v[j-1]*v[j] for j in sites) for v in z]
# Symmetries of the alternating cycle, plus complementary basis strings.
perms=[tuple((s*j+k)%8 for j in sites) for s in (1,-1) for k in range(0,8,2)]
def perm(i,p):return sum(((i>>j)&1)<<p[j] for j in sites)
orbits=[];done=set()
for i in idx:
 if i in done: continue
 orbit={perm(i,p)^f:p for p in perms for f in (0,255)}
 assert not set(orbit)&done
 done.update(orbit);orbits.append((i,[(l,[p.index(k) for k in sites]) for l,p in orbit.items()]))
assert len(done)==256
nbr=[[i^(1<<j) for j in sites] for i in idx]
base=int(T*D);assert base==T*D
norm=base**N*factorial(N)
def thermal(node):
 H=node*(D//40);tr=[0]*93
 for i,orbit in orbits:
  v=[int(l==i) for l in idx];u=[0]*256;c=norm
  for k in range(N+1):
   u=[x+c*y for x,y in zip(u,v)]
   if k==N:break
   v=[a*b+H*(v[j]+v[l]+v[n]+v[r])+G*(v[k1]+v[m]+v[o]+v[s]) for a,b,(j,k1,l,m,n,o,r,s) in zip(diag,v,nbr)]
   c//=base*(k+1)
  assert c==1
  for l,p in orbit:
   xx=[u[i^(1<<p[a])^(1<<p[b])] for a,b in pairs];zz=[z[l][a]*z[l][b] for a,b in pairs]
   col=[u[i]]+[u[i^(1<<j)] for j in p]+xx+[-a*b for a,b in zip(xx,zz)]+[a*u[i] for a in zz]
   tr=[a+b for a,b in zip(tr,col)]
 assert tr[0]>=256*norm and len(tr)==93
 return [Q(x,tr[0]) for x in tr]
rows=[[] for _ in range(31)]
for line in Path('field_words.txt').read_text().splitlines():
 k,w,x=line.split();assert 0<=int(k)<=30 and len(w)==8 and set(w)<=set('012345') and int(x)>0
 rows[int(k)].append((list(map(int,w)),int(x)))
def free(row):
 out=[0]*93
 for w,mass in row:
  for p in perms:
   v=[[(-1)**w[i] if w[i]//2==a else 0 for i in p] for a in range(3)]
   col=[1]+v[0]+[a[i]*a[j] for a in v for i,j in pairs]
   out=[a+mass*b for a,b in zip(out,col)]
 return [Q(x,8*10**12) for x in out]
# Spin flip and complex conjugation kill all other one/two site moments.
e=4*B**2/(8*40**2);delta=err+e+Q(1,10**7)
assert 24*delta<Q('.029')
low=[]
for k,row in enumerate(rows):
 t=thermal(k);f=free(row);reserve=1-f[0]
 assert reserve>Q('.031') and max(abs(x-y) for x,y in zip(t[1:],f[1:]))<Q(1,10**7)
 def pair(a,i,j):return t[9+28*a+pairs.index((i,j))]
 # stationary M on decoration 1; endpoints 0 and 2
 w=(1+Q(G,2*D))*pair(2,0,1)-(1+pair(2,0,2)+Q(k,40)*pair(1,0,1))/2
 lo=w-3*err-Q(1,D);assert lo>Q('.00627');low.append(lo)
 print(k,float(reserve),float(lo))
assert min(low)-Q(5,2)*e>Q('.0032')
print('31 nodes; all 8+84 allowed moments checked, 184 vanish by symmetry; interval passed',float(min(low)-Q(5,2)*e),float(24*delta))
