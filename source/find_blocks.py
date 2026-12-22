from explore import *
L=12; n=14500
w=sample(L,n); A=build(w); b=np.zeros(len(A));b[0]=1
m,c,v=gibbs(.5,1.68,L);b[1:L+1]=m;b[L+1:L*2]=m*m;d=np.r_[np.zeros(L+1),(c*L/np.arange(L-1,0,-1)).flatten()];R=linprog(np.r_[np.zeros(n),-1],A_eq=np.column_stack((A,-d)),b_eq=b,method='highs-ds');print(R.message,-R.fun,v,m,c)
p=np.rint(R.x[:-1]*10**12).astype(np.int64); p[p.argmax()]+=10**12-p.sum();print(A@p/1e12-b+d*R.fun)
with open('blocks_candidates.txt','w') as f:
 for j in np.where(p>0)[0]:print(''.join(map(str,w[j])),p[j],file=f)
print(gibbs(.5,1.68,26)[1][:,11:]); print(np.linalg.norm(c,ord=1));print(c.sum(1))
