"""Heisenberg derivatives of X at g=1/2 using real integer Pauli coefficients."""
from collections import Counter
from math import factorial
from fractions import Fraction as Q
L=61; mid=L//2
def prod(A,B):
 s=0;c=''
 for a,b in zip(A,B):
  if a=='I':c+=b
  elif b=='I':c+=a
  elif a==b:c+='I'
  else:s+=1 if a+b in ['XY','YZ','ZX'] else -1;c+=next(x for x in 'XYZ' if x not in (a,b))
 return s%4,c
def step(v):
 out=Counter()
 for w,t in v.items():
  for a,k in [('ZZ',2),('X',1)]:
   for i in range(L+1-len(a)):
    n,c=prod(a.rjust(len(a)+i,'I').ljust(L,'I'),w)
    if n%2:out[c]+=t*(2-n)*k
 return {w:t for w,t in out.items() if t}
v={'I'*mid+'X'+'I'*mid:1}
