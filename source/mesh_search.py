"""Optional discovery only; verification uses mesh.txt, not SciPy."""
from explore import *
from pathlib import Path
L=12;n=14500;w=sample(L,n);A=build(w);b=np.zeros(len(A));b[0]=1
pool=set()
def solve(i,j,full):
 g=i/200;t=j/200;m,c,v=gibbs(g,t,L);b[1:L+1]=m;b[L+1:L*2]=m*m;d=np.r_[np.zeros(L+1),(c*L/np.arange(L-1,0,-1)).flatten()];ids=np.arange(n) if full else np.array(sorted(pool));R=linprog(np.r_[np.zeros(len(ids)),-1],A_eq=np.column_stack((A[:,ids],-d)),b_eq=b,method='highs-ds',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
 if not R.success:
  if full:raise RuntimeError(R.message)
  return solve(i,j,True)
 p=np.rint(R.x[:-1]*10**12).astype(np.int64);p[p.argmax()]+=10**12-p.sum();sel=np.where(p>0)[0];pool.update(ids[sel]);return (-R.fun,v,[( ''.join(map(str,w[ids[k]])),p[k]) for k in sel])
for i in range(65,121,5):
 for j in [round(1.35*i+195),round(1.35*i+206)]: solve(i,j,True)
print('pool',len(pool),flush=True)
with open('mesh_candidates.txt','w') as out:
 for i in range(65,121):
  for j in range(round(1.30*i+197),round(1.30*i+215)):
   amp,v,data=solve(i,j,False)
   if v>.0001 and amp>1.003:print(i,j,round(10**12/amp),*(x for pair in data for x in pair),file=out)
