"""Enumerate maximal commuting Pauli subgroups by lexicographic cosets, then all signs."""
from itertools import product
from forward import prod
from functools import lru_cache
@lru_cache(None)
def mul(a,b):return prod(a,b)
def generate(n=4):
 id='I'*n
 sub={(id,):()}
 for k in range(n):
  new={}
  for group,gens in sub.items():
   for chars in product('IXYZ',repeat=n):
    w=''.join(chars)
    if w<=group[-1] or any(mul(w,g)[0]%2 for g in gens):continue
    extra=[mul(w,g)[1] for g in group]
    if min(extra)!=w:continue
    new[group+tuple(sorted(extra))]=gens+(w,)
  sub=new
 from math import prod as product_of
 assert len(sub)==product_of(2**j+1 for j in range(1,n+1))
 for group,gens in sub.items():
  for bits in product([1,-1],repeat=n):
   state={id:1}
   for g,s in zip(gens,bits):
    for w,t in list(state.items()):
     p,a=mul(w,g);assert p%2==0
     state[a]=t*s*(1-p)
   yield state
