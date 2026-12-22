if not __debug__: raise RuntimeError('assertions required')
"""Exact rational certificate for the ordinary uniform eight-site TFIM. Python stdlib only."""
from fractions import Fraction as Q
from math import factorial
words='44444444 00000111 00100101 04405555 04050405 00232323 00230232 00440044 02030203 04040505 00004444 45454545 22223333 01010101'.split()
def col(w):
 a=[[int(int(c)//2==k)*(-1)**int(c) for c in w] for k in range(3)]
 return [8,sum(a[0])]+[sum(v[i]*v[(i+r)%8] for i in range(8)) for v in a for r in range(1,5)]
n=14;A=[[Q(x,8) for x in row]+[Q(i==j) for j in range(n)] for i,row in enumerate(zip(*map(col,words)))]
for i in range(n):
 k=next(k for k in range(i,n) if A[k][i]);A[i],A[k]=A[k],A[i];A[i]=[x/A[i][i] for x in A[i]]
 for k in range(n):
  if k!=i:A[k]=[x-A[k][i]*y for x,y in zip(A[k],A[i])]
B=[row[n:] for row in A];L=max(sum(map(abs,row)) for row in B)
# Reduce trace by rotations and simultaneous bit inversion of the initial string.
idx=range(256);z=[[1-2*((i>>j)&1) for j in range(8)] for i in idx]
diag=[5*sum(a[j-1]*a[j] for j in range(8)) for a in z];nbr=[[i^(1<<j) for j in range(8)] for i in idx]
N=64;D=10**N*factorial(N);tr=[0]*14;done=set()
for i in idx:
 if i in done:continue
 orbit={(((i<<k)|(i>>(8-k)))&255)^f for k in range(8) for f in (0,255)};done.update(orbit)
 v=[int(j==i) for j in idx];u=[0]*256;c=D
 for k in range(N+1):
  u=[x+c*y for x,y in zip(u,v)]
  v=[a*b+4*sum(v[j] for j in js) for a,b,js in zip(diag,v,nbr)];c//=10*(k+1)
 for l in orbit:
  # find rotation taking i to l (possibly followed by inversion)
  k=next(k for k in range(8) if (((i<<k)|(i>>(8-k)))&255) in (l,l^255));j=(-k)%8
  xx=[u[i^(1<<j)^(1<<((j+r)%8))] for r in range(1,5)];zz=[z[l][0]*z[l][r] for r in range(1,5)]
  vals=[u[i],u[i^(1<<j)]]+xx+[-a*b for a,b in zip(xx,zz)]+[a*u[i] for a in zz];tr=[a+b for a,b in zip(tr,vals)]
err=Q(72,10)**(N+1)/factorial(N+1)/(1-Q(72,10*(N+2)));assert err<Q(1,10**30) and tr[0]>=256*D
b=[Q(x,tr[0]) for x in tr];p=[sum(x*y for x,y in zip(row,b)) for row in B];W=Q(7,5)*b[10]-(1+b[11])/2-Q(2,5)*b[6]
assert min(p)-2*L*err>Q(1336,10**6) and Q(7928,10**6)+5*err<W<Q(7929,10**6)-5*err
print('inverse norm',L,'error',float(err),'W',float(W),'min weight',float(min(p)),'moments',list(map(float,b)))
for w,x in zip(words,p):print(w,float(x))
