import numpy as np
from scipy.optimize import linprog
from scipy.linalg import toeplitz

def gibbs(g,T,L):
 k=np.arange(4096)*np.pi/2048;a=g-np.exp(1j*k);F=np.fft.fft(a*np.divide(np.tanh(abs(a)/T),abs(a),out=np.full(len(a),1./T),where=abs(a)>0)).real/len(k)
 m=F[0];xx=[];yy=[];zz=[]
 for r in range(1,L):
  xx.append(-F[r]*F[-r]);i=np.arange(r);d=i[:,None]-i
  yy.append(np.linalg.det(-F[d-1]));zz.append(np.linalg.det(-F[d+1]))
 w=(1+g/2)*zz[0]-(1+zz[1]+g*yy[0])/2
 return m,np.array([xx,yy,zz]),w

def sample(L,n):
 rng=np.random.default_rng(450);shape=(n,L)
 # X or Z, with persistent axes, correlated signs, occasional Y dimers
 u=rng.random(shape);z=rng.random(shape);a=rng.random((n,1));p=rng.random((n,1))*.8
 for j in range(1,L):u[:,j]=np.where(z[:,j]<p[:,0],u[:,j-1],u[:,j])
 w=np.where(u<a,0,4);w+=(w==0)&(rng.random(shape)<.045)
 w+=(w==4)&(np.cumprod(np.where(rng.random(shape)<.14,-1,1),axis=1)<0)
 for j in range(L-1):w[rng.random(n)<.036,j:j+2]=[2,3]
 sel=rng.random(shape)<.018;w[sel]=rng.integers(2,4,sel.sum());return w

def build(w):
 n,L=w.shape;f=[np.ones(n)];x=np.where(w<2,1-2*w,0);f.extend(x.T)
 for a in range(3):
  y=(w//2==a)*(1-2*(w%2));f.extend([(y[:,:-r]*y[:,r:]).sum(1)/(L-r) for r in range(1,L)])
 return np.array(f)

def test(L,n):
 w=sample(L,n);A=build(w);b=np.zeros(len(A));b[0]=1
 for g,T in [(.8,2),(.6,1.8),(.4,1.55),(.5,1.68),(.45,1.6),(.35,1.48)]:
  m,c,v=gibbs(g,T,L);b[1:L+1]=m;b[L+1:L*2]=m*m;d=np.r_[np.zeros(L+1),(c*L/np.arange(L-1,0,-1)).flatten()];R=linprog(np.r_[np.zeros(n),-1],A_eq=np.column_stack((A,-d)),b_eq=b,method='highs-ds');print(L,g,T,m,v,-R.fun if R.success else R.message,flush=True)
if __name__=='__main__':
 print(gibbs(.8,2,6));test(12,14500);test(16,18500)
