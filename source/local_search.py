from stab4 import generate
from forward import *
import numpy as np
from scipy.optimize import linprog
from chain_certificate import m,C
from itertools import product
A=list(generate());print(len(A))
def col(w):return np.array([a.get(w,0) for a in A])
names=[];B=[];b=[]
for w in map(''.join,product('IXYZ',repeat=4)):
 if w.count('I')<2 or (w.count('Y')+w.count('Z'))%2:continue
 s=w.strip('I');u=0
 if not s:u=1
 elif s=='X':u=m
 elif len(s)>1 and s[0]==s[-1]:u=C[len(s)-1]['XYZ'.index(s[0])]+(m*m if s[0]=='X' else 0)
 names.append(w);B.append(col(w));b.append(float(u))
for s in ['YXZ','XYY','XZZ','XYZ','XZY']:
 names.append(s);B.append(col(s+'I')-col(s[::-1]+'I'));b.append(0.)
f=[]
for j in range(1,11):
 v=step(v);f.append(v)
for t in [.04,.06,.07,.08,.09,.10,.11,.12,.13,.14,.15,.18]:
 d=Counter();err=(6*t)**11/factorial(11)
 for i,r in enumerate(f,1):
  for w,u in r.items():
   z=u*t**i/factorial(i);a=mid-len(w)+len(w.lstrip('I'));c=len(w.rstrip('I'))-mid-1
   if a>c:w=w[::-1];a,c=c,a
   if a>1 or c>2:err+=abs(z)
   else:d[w[mid-1:mid+3]]+=z
 y=sum(u*col(w) for w,u in d.items());res=linprog(y,A_eq=B,b_eq=b,method='highs-ds',options={'dual_feasibility_tolerance':1e-10})
 print(t,res.fun-err,err, {w:round(float(u)*10**10) for w,u in zip(names,res.eqlin.marginals) if abs(u)>1e-10} if t in (.08,.10,.12) else '')
