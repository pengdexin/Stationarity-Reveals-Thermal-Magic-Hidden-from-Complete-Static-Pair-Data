"""Pointwise forward readout and two-neighbor signed Pauli filter. Standard library only."""
if not __debug__: raise RuntimeError('assertions required')
from forward import v, mid, step, Counter, factorial, Q
from chain_certificate import m, C, err, w, Path
from stab4 import generate
from math import lcm
# Test the elementary three-site dual separately. Affine in q; check endpoints.
base={'III':-1,'IXI':1,'IZZ':1,'ZZI':1,'ZIZ':-1}
slope={'III':-2,'IXI':2,'IIX':1,'XII':1,'IXX':-1,'XXI':-1,'IYY':-1,'YYI':-1,'IZY':-1,'IZZ':1,'XYI':-1,'YII':-1,'YIZ':1,'YXI':1,'YZI':-1,'ZIY':1,'ZZI':1}
def dot(a,b):return sum(t*b.get(s,0) for s,t in a.items())
A=list(generate(3));assert len(A)==1080
for q in [Q(0),Q(1,25)]:
 gap=min(-a.get('ZXZ',0)-dot(a,base)+q*(a.get('YXZ',0)+a.get('ZXY',0)-dot(a,slope)) for a in A)
 print('three-site dual q,gap',q,gap);assert gap>=0
# Weighted polynomial for a single central site. Reflect each string towards the right.
poly=Counter();t=Q(1,10);tail=(6*t)**11/factorial(11);coeff=[];bulk=[]
for k in range(1,29):
 assert all(s[0]==s[-1]=='I' for s in v)
 v=step(v)
 assert all(v.get(s[::-1])==z for s,z in v.items())
 keep={s.strip('I'):z for s,z in v.items() if s[mid-1]==s[mid+1]=='Z'}
 assert all(s=='ZXZ' for s in keep)
 coeff.append(Q(keep.get('ZXZ',0),factorial(k)))
 # A word survives the unsigned graph-stabilizer average iff it commutes with every ZXZ.
 def survives(s):
  return all((a in 'YZ')==((b in 'XY')!=(c in 'XY')) for a,b,c in zip(s,'I'+s,s[1:]+'I'))
 filt={s:z for s,z in v.items() if survives(s)}
 assert all(s.strip('I')=='ZXZ' for s in filt)
 bulk.append(Q(sum(filt.values()),factorial(k)))
 if k>10:continue
 for s,z in v.items():
  p=z*t**k/factorial(k);lo=len(s)-len(s.lstrip('I'));hi=len(s.rstrip('I'))-1
  if mid-lo>hi-mid:s=s[::-1]
  if s[:mid-1].strip('I') or s[mid+3:].strip('I'):tail+=abs(p)
  else:poly[s[mid-1:mid+3]]+=p
D=10**10;dual=Counter();value=Q(0);norm=Q(0)
for line in Path('local_dual.txt').read_text().splitlines():
 s,u=line.split();a=Q(int(u),D)
 if len(s)==3:
  dual[s+'I']+=a;dual[s[::-1]+'I']-=a;continue
 assert len(s)==4 and s.count('I')>=2
 dual[s]+=a;h=s.strip('I');z=Q(0)
 if not h:z=1
 else:
  norm+=abs(a)
  if h=='X':z=m
  elif len(h)>1 and h[0]==h[-1]:z=C[len(h)-1]['XYZ'.index(h[0])]+(m*m if h[0]=='X' else 0)
 value+=a*z
poly.subtract(dual);den=lcm(*(u.denominator for u in poly.values()))
r={s:int(den*u) for s,u in poly.items()};assert all(r[s]==den*u for s,u in poly.items())
A=list(generate());assert len(A)==36720
loss=Q(min(dot(a,r) for a in A),den)
bound=value-9*err*norm+loss-tail
print('local four-site: value, rounding, dual defect, omitted, lower, norm',*[float(x) for x in (value,9*err*norm,loss,tail,bound,norm)])
assert bound>Q('.000226') and tail<Q('.00000228') and loss>-Q('0.00000001') and norm<1
t=Q(7,10)
c=sum(x*t**k for k,x in enumerate(coeff,1));e=(6*t)**29/factorial(29)
assert Q('-.779321')<c-e<c+e<Q('-.779320') and e<Q('1.35e-13')
contrast=-2*c*(w-5*err)-2*e
assert contrast>Q('.01235') and value>Q('.00022893') and norm<Q('.583')
print('filter t,c,error,contrast',float(t),float(c),float(e),float(contrast))
print('1080 three-site and 36720 four-site states; both readout certificates passed')
cb=sum(x*t**k for k,x in enumerate(bulk,1))
assert Q('-.686186')<cb-e<cb+e<Q('-.686185')
gap=-2*cb*(w-5*err)-2*e
assert gap>Q('.01087')
print('unsigned bulk filter coefficient, contrast lower',float(cb),float(gap),'passed')
from bulk_polynomial import reference
assert reference==cb
print('Laurent response equals commutator sum exactly at reference field')
# Extend unmodified evolution to the reference box. The first derivative is field independent.
from chain_certificate import delta,h,exp_hi
sensitivity=Q(0)
for s,a in dual.items():
 z=s.strip('I')
 if z=='X':sensitivity+=abs(a)
 elif len(z)>1 and z[0]==z[-1] and s.count('I')==2:
  sensitivity+=abs(a)*(4 if z[0]=='X' else len(z)-1)
evolution=4*h*Q('.1')*(exp_hi((6+4*h)*Q('.1'))-1)
assert sensitivity<Q('.243') and evolution<Q('.000033')
assert bound-sensitivity*delta-evolution>Q('.000165')
print('unmodified forward box lower',float(bound-sensitivity*delta-evolution),'passed')
