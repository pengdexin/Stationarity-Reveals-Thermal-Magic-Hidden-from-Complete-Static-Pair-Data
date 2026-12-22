"""Bernstein bound for the spatially averaged, Pauli-filtered Ising response."""
from fractions import Fraction as Q
from math import comb, factorial
from collections import defaultdict
if not __debug__:raise RuntimeError('assertions required')
# Keys = (Laurent power of z, power of g). F = (g-z)^2-q; multiply by q each round.
v={(2,0):1,(0,0):-1,(-1,1):1,(1,1):-1}
q={(0,0):1,(0,2):1,(1,1):-1,(-1,1):-1}
t=Q(7,10);lo=Q('.32');hi=Q('.61')
a=[Q(0)]*29
for k in range(1,15):
 for (r,j),x in v.items():
  if r==2:a[j]+=Q((-1)**k*x,2*factorial(2*k))*(4*t)**(2*k)
 u=defaultdict(int)
 for (r,j),x in v.items():
  for (s,h),y in q.items():u[r+s,j+h]+=x*y
 v=u
n=len(a)-1
b=[sum(a[k]*comb(k,j)*lo**(k-j) for k in range(j,n+1))*(hi-lo)**j for j in range(n+1)]
beta=[sum(b[j]*Q(comb(k,j),comb(n,j)) for j in range(k+1)) for k in range(n+1)]
reference=sum(x/2**j for j,x in enumerate(a));error=(4*(1+hi)*t)**29/factorial(29)
print('Bernstein range, remainder, reference',float(min(beta)),float(max(beta)),float(error),float(reference))
assert min(beta)>Q('-.848') and max(beta)<Q('-.5668')
assert error<Q('1.05e-12') and -2*max(beta)*Q('.001')-2*error>Q('.00113')
assert Q('-.686186')<reference<Q('-.686185')
print('field-uniform unsigned bulk response passed')
