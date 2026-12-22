if not __debug__: raise RuntimeError('assertions required')
"""Continuous TFIM region. Only integer/rational comparisons are used. No LP."""
from chain_certificate import Q,det,exp_hi,factorial,Path
from math import comb

D=10**12;eps=Q(2,D);s=Q('.9998');rho=Q('.64');h=Q(1,200)
# Tanh Taylor: odd derivatives at zero (integers).
A=[1]
for k in range(1,55):A.append(-sum(comb(2*k,2*j+1)*A[j]*A[k-1-j] for j in range(k)))
assert 10*Q(96,130)**111/(1-Q(96,130))<Q(1,D)
assert (exp_hi(Q('1.50'))-1)/(exp_hi(Q('1.50'))+1)<rho
assert rho+18*eps<1 and 2*rho**19/(1-rho)+25*Q(4,3)/4**19<Q('.0012')
# vertex Fourier symbol: exact integer coefficients in units of 1/(109! j^109)
def symbol(i,j):
    den=factorial(109)*j**109
    # Horner in (i-200z)(i-200/z)
    v=[A[-1]];fac=1
    for k in range(53,-1,-1):
        v=[(i*i+40000)*x-200*i*(y+z) for x,y,z in zip([0]+v+[0],v+[0,0],[0,0]+v)]
        fac*=(2*k+3)*(2*k+2)*j*j;v[len(v)//2]+=fac*A[k]
    return {r:round(Q((i*v[54+r]-200*v[53+r])*D,den)) for r in range(-32,33)}
def certificate(row):
    fields=row.split();i,j,p=map(int,fields[:3]);g=Q(i,200);T=Q(j,200);p=Q(p,D);alpha=p/s**2
    assert 0<alpha<1 and Q('.32')<=g<=Q('.61') and T>=Q('1.41') and (1+g)/T<Q('.96')
    assert 1+g*g<Q('.75')**2*T*T and 1+g*g+Q(5,2)*g<T*T and 3*(g+2)<5*T
    F=symbol(i,j);m=Q(F[0],D);assert 0<m<Q('.30')
    def moment(r):return [Q(-F[r]*F[-r],D**2)]+[Q(det([[-F[a-b+t] for b in range(r)] for a in range(r)]),D**r) for t in (-1,1)]
    # retain r=1..18 plus a column-norm tail
    C=[None]+[moment(r) for r in range(1,19)]
    w=(1+g/2)*C[1][2]-(1+C[2][2]+g*C[1][1])/2
    num=[0]*12;raw=[[0]*12 for _ in range(3)];mass=0
    assert len(fields)%2==1
    for word,weight in zip(fields[3::2],fields[4::2]):
        u=int(weight);assert len(word)==12 and set(word)<=set('012345') and u>0;mass+=u
        v=list(map(int,word))
        for a,x in enumerate(v):
            if x<2:num[a]+=u*(-1)**x
            for b in range(a+1,12):
                if x//2==v[b]//2:raw[x//2][b-a]+=u*(-1)**(x+v[b])
    assert mass==D and max(abs(m-s*Q(x,D)) for x in num)+eps<Q('.00007')
    S=Q(0)
    for r in range(1,19):
        for a in range(3):
            d=Q(raw[a][r],12*D) if r<12 else 0
            if a==0 and r<12:d-=Q(sum(x*y for x,y in zip(num,num[r:])),12*D**2)
            S+=abs(C[r][a]-p*d)+(3 if a==0 else r*r)*eps
    S+=2*rho**19/(1-rho)+25*Q(4,3)/4**19
    return (i,j),(alpha,S,w-5*eps,m)
# For either coordinate, bounds on symbol first and second derivatives.
B=Q('.71');H=Q('3.1');assert 1/Q('1.41')<B and 4*B**2+2*B**2<H
# linear interpolation in each coordinate successively
I=h*h/4
errC=I*(2*(H/(1-rho)**2+2*B**2/(1-rho)**3)+H*rho+B**2)
errW=I*((1+Q('.61')+rho)*H+B**2+2*B)
assert errC<Q('.0006') and errW<Q('.00006') and H*I<Q('.00002')
# average block law weighted by alpha: avoid periodic means by centering the mixture
# at each position before shifting to the true mean; alpha-weighting changes that mean.
def cell(v):
    a,S,w,m=zip(*v);span=max(m)-min(m)+2*eps
    shift=H*I+span*(max(a)-min(a))/min(a)
    # within-block fluctuations of node means (same-position mean independent of cuts)
    res=max(S)+errC+Q(11,8)*(span+Q(".00014"))**2
    row=2*res/((1-max(a))*Q('.69')**2)
    return min(w)-errW,row,shift
if __name__=='__main__':
    import sys
    test='--select' in sys.argv
    filename='mesh_candidates.txt' if test else 'mesh.txt'
    rows=Path(filename).read_text().splitlines();nodes={};source={}
    for line in rows:
        key,v=certificate(line);nodes[key]=v;source[key]=line
    cells={}
    def corners(i,j):return [(i+x,j+y) for x in (0,1) for y in (0,1)]
    for i,j in nodes:
        pts=corners(i,j)
        if not all(p in nodes for p in pts):continue
        w,r,z=cell([nodes[p] for p in pts]);
        if w>Q('.001') and r<Q('.49') and z<Q('.00012'):cells[i,j]=(w,r,z)
    assert len(nodes)==len(rows) and len(cells)==513
    used=sorted({k for i,j in cells for k in corners(i,j)})
    assert len(used)==646
    if test:Path('mesh.txt').write_text(''.join(source[k]+'\n' for k in used))
    else:assert set(used)==set(nodes)
    columns=[]
    for i in range(65,120):
        ys=sorted(j for x,j in cells if x==i);lo=ys[0];hi=ys[-1]+1
        assert ys==list(range(lo,hi))
        if columns:assert max(lo,columns[-1][1])<min(hi,columns[-1][2])
        if 70<=i<110:assert 10*lo<=13*i+2070 and 13*(i+1)+2110<=10*hi
        columns.append((i,lo,hi))
    assert sum(hi-lo for _,lo,hi in columns)==len(cells)
    # The figure uses only the verified integer coordinates, in grid units.
    Path('meshplot.tex').write_text(''.join(r'\fill[sea!55] (%d,%d) rectangle (%d,%d);'%(i,l,i+1,u)+'\n' for i,l,u in columns))
    Path('cells.csv').write_text('i,j,w_lower_rounded,row_upper_rounded,shift_upper_rounded\n'+''.join(f'{i},{j},{float(w):.12g},{float(r):.12g},{float(z):.12g}\n' for (i,j),(w,r,z) in sorted(cells.items())))
    print(len(used),'nodes',len(cells),'closed cells; band coverage passed')
    print('min w bound, max row bound, max shift bound (rounded)',*[float(fn(v[k] for v in cells.values())) for k,fn in enumerate([min,max,max])])
