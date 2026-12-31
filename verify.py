#!/usr/bin/env python3
"""Exact rank certificates for non-maximal isotropic Grassmannians.
Run with assertions enabled.
Python 3.9+, NumPy and a C compiler with standard CBLAS sgemm.
All matrix data are generated locally. No random state or result cache.
The final assertion requires an empty list of unresolved formats.
"""
EXTRA=(48,56,75,102,129,156,183,210)
from pathlib import Path
import os,sys,shutil,subprocess,tempfile
from collections import defaultdict
if not __debug__:raise RuntimeError('Assertions are part of the certificate.')
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'

def compile_test(path):
    src=path/'replay.c'
    src.write_text(ENGINE)
    exe=path/'replay'
    cc=shutil.which('cc')
    if sys.platform=='darwin':
        zig=shutil.which('zig')
        for root in (Path.home()/'.cache/isotropic-verifier',):
            if (root/'ziglang/zig').exists():
                zig=str(root/'ziglang/zig')
                break
        if zig and Path('/Library/Developer/CommandLineTools/SDKs').exists():
            sdk=sorted(Path('/Library/Developer/CommandLineTools/SDKs').glob('MacOSX*.sdk'))[-1]
            arch='aarch64' if subprocess.check_output(['sysctl','-n','hw.optional.arm64']).strip()==b'1' else 'x86_64'
            cc=[zig,'cc','-target',arch+'-macos','-isysroot',str(sdk),'-isystem',str(sdk/'usr/include'),'-F'+str(sdk/'System/Library/Frameworks')]
            if arch=='aarch64': cc+=['-mcpu=apple_m1']
        else: cc=[cc or 'clang']
        flags=['-framework','Accelerate']
    else:
        cc=[cc or 'gcc']
        flags=['-lblas','-lm']
    subprocess.run(cc+['-O3','-std=c11',str(src),'-o',str(exe)]+flags,check=True)
    return exe

def cubic_plan(s,n,L):
    h=54 if s else 27
    if L==1:
        a=n-h
        b=((9*a*a+6*a-14) if s else (9*a*a+15*a+88))//162
        return h,(6*n-160 if s else 3*n-38),b,1
    assert L==2 and n==2*h
    return h,h*h//9,(6*n-484 if s else 3*n-119),0

def do_test(args):
    exe,line=args
    data=list(map(int,line.split()))
    s,n,k,L,h,r,b,f,m,upper,seed=data[:11]
    assert s in (0,1) and L in (0,1,2,3) and 0<=f<=b and r>0 and 0<m<=4096 and seed>0
    assert len(data)==11+n+3*f*L
    dim=D(s,n,k)
    t=T(s,n,k)
    mixed=L==0 and b>0
    if mixed:
        assert not (h or f or upper) and k==4 and n==36 and r*t+b*(n-2*k+1+s)<=dim
    elif L in (0,3):
        assert not (b or f) and bool(h)==(L==3)
        assert r==dim//t and upper==int(dim%t!=0)
    else:
        assert k==3 and (h,r,b,upper)==cubic_plan(s,n,L)
    # One finite deterministic backup sequence for a vanishing pivot minor.
    for trial in range(5 if L==3 else 1):
        if trial:
            seed=197009+trial*12203
            rng=Random(seed+97*n+k)
            h=20+20*trial
            if trial in (2,4):m=max(2,m//2)
            w=[rng.randrange(m) for j in range(n//2)]
            weights=[a for i in w for a in (i,(-i)%m)]+[0]*(n%2)
            line=' '.join(map(str,[s,n,k,L,h,r,b,f,m,upper,seed]+weights))
        result=subprocess.run([str(exe)],text=True,input=line+'\n',capture_output=True)
        if result.returncode==0:break
        if result.returncode!=1 or 'FAIL' not in result.stdout and 'short nest' not in result.stdout:break
    if result.returncode!=0:raise ArithmeticError((data[:11],result.stdout,result.stderr))
    z=result.stdout.strip().split()
    assert z[0]=='ok' and list(map(int,z[1:8]))==[s,n,k,L,r,b,m]
    q,left,w=map(int,z[8:])
    key=(s,n,k,0 if L==3 else L)
    if L==3:
        assert q==r and left==dim-r*t and 1<=w<=r
        assert m>1 and m&(m-1)==0
        if trial:print('Nonzero minor on retry',s,n,k,trial,flush=True)
        return key,dim,m,False
    d=dim-L*D(s,n-h,k)+(D(s,n-2*h,k) if L==2 else 0)
    width=n-2*k+1+s if mixed else 3*h*L
    assert d==q*m+left+L*f*h*3
    assert q==r//m*t+((b-f)//m)*width
    assert w==r%m*t+((b-f)%m)*width+upper*(3*h if L else t)
    return ((s,n,k,r,b) if mixed else key),d,m,mixed

def matrix_tests():
    from concurrent.futures import ThreadPoolExecutor
    seen=set()
    MIX.clear()
    nrows=blocks=0
    lines=PLANS.strip().splitlines()
    with tempfile.TemporaryDirectory() as tmp:
        exe=compile_test(Path(tmp))
        # CPU BLAS runs one thread per job. Separate processes have
        # no common matrix storage, pivot choices or random state.
        with ThreadPoolExecutor(max_workers=2) as pool:
            for i,(key,d,m,mixed) in enumerate(pool.map(do_test,((exe,line) for line in lines)),1):
                if mixed:
                    s,n,k,r,b=key
                    MIX[s,n].append((r,b))
                else:
                    assert key not in seen
                    seen.add(key)
                nrows+=d
                blocks+=m
                if i%10==0 or d>=180000:print('Verified matrix',i,'of',len(lines),key,'dimension',d,flush=True)
    for s,h in enumerate([27,54]):
        for n in range(10 if not s else 8,h+18,1+s):assert (s,n,3,0) in seen
        for n in range(h+8,2*h+8,1+s):assert (s,n,3,1) in seen
        assert (s,2*h,3,2) in seen
    print('Exact configurations',len(lines),'finest characters',blocks,'total dimensions',nrows,flush=True)
    assert all((0,n,3,0) in seen for n in EXTRA)
    return seen

def small_checks():
    for n,k,r,dims in [(8,3,4,[40,47,52,55,56]),(9,3,6,[78,83,84]),(10,4,13,[195,206,209,210])]:
        assert [tangent(0,n,k,r+i) for i in range(len(dims))]==dims
        assert dims[0]==r*T(0,n,k) and dims[-1]==D(0,n,k)
        if n%2==0:assert spin(n,k,r)==(2**(n//2-1)-r)**2
    print('Exceptional orthogonal tangent and normal-space ranks verified.',flush=True)
    for s in range(2):
        for d in range(4,8,1+s):assert rect(s,d)==81*d
        h=54 if s else 27
        for a in range(8,h+8,1+s):
            A=lambda x:(9*x*x+(6 if s else 15)*x+(-14 if s else 88))//2
            c=lambda x:(6*x-160 if s else 3*x-38)
            R=-77 if s else 616
            for n in (a,a+h,a+2*h,a+3*h):
                assert 81*D(s,n,3)==T(s,n,3)*A(n)+R
                assert A(n+h)-A(n)==81*c(n+h)
                assert c(n+h)-c(n)==h*h//9
                assert 0<A(n)%81<81
                if s and n>=18:assert A(n)//81==D(s,n,3)//T(s,n,3)
        for n in range(h+18,300,1+s):
            q=A(n)//81
            if not s and n in EXTRA: continue
            assert q*T(s,n,3)<D(s,n,3)<(q+1)*T(s,n,3)
            assert D(s,n-h,3)<= (A(n-h)//81+1)*T(s,n-h,3)
            assert D(s,n-h,3)>= (A(n-h)//81)*T(s,n-h,3)
        assert T(s,300-h,3)>abs(R)
    print('Six rectangles and cubic residues verified.',flush=True)

from itertools import combinations
from random import Random
import numpy as np
def rank(x):
 x=x.copy()%127
 r=0
 for i in range(x.shape[1]):
  js=np.flatnonzero(x[r:,i]%127)
  if not len(js):continue
  j=r+js[0]
  if j!=r:x[[r,j]]=x[[j,r]]
  x[r]=x[r]*pow(int(x[r,i]),-1,127)%127
  x[r+1:]-=x[r+1:,i,None]%127*x[r]
  r+=1
  if r==x.shape[0]:break
 return r
def gram(n,s):
 b=np.zeros((n,n),dtype='i')
 for j in range(0,n-1,2):b[j,j+1]=1;b[j+1,j]=1-2*s
 if n%2 and not s:b[-1,-1]=1
 return b
def frame(B,k,s,rng):
 n=len(B)
 a=np.array([[rng.randrange(127) for i in range(k)] for j in range(n)],dtype='i')
 a[:2*k]=0;a[0:2*k:2]=np.eye(k,dtype='i')
 c=a.T@B@a
 for i in range(k):
  a[2*i+1,i]=rng.randrange(127) if s else -64*int(c[i,i])%127
  for j in range(i):
   a[2*i+1,j]=rng.randrange(127)
   a[2*j+1,i]=(2*s-1)*(a[2*i+1,j]+int(c[i,j]))%127
 assert not (a.T@B@a%127).any()
 return a
def rect(s,d,seed=183):
 rng=Random(seed)
 dims=[9,9,d];rows=[]
 for a,n in enumerate(dims):
  x,y=dims[:a]+dims[a+1:]
  for _ in range(n):
   B=np.zeros((x+y,x+y),dtype='i')
   B[:x,:x]=gram(x,s);B[x:,x:]=gram(y,s)
   h=frame(B,3,s,rng)
   for i,j in combinations(range(3),2):
    z=np.outer(h[:x,i],h[x:,j])-np.outer(h[:x,j],h[x:,i])
    for l in range(n):
     t=np.zeros(dims,dtype='i');q=[slice(None)]*3;q[a]=l;t[tuple(q)]=z
     rows.append(t.ravel())
 return rank(np.stack(rows))

def square_rectangles():
    """Certify the square tensors with d, d, 9 planes in the cubic induction."""
    for s in (0, 1):
        for d in range(4, 8, 1+s):
            rng = Random(183)
            dims = (9, 9, d)
            rows = []
            for axis, count in enumerate((d, d, 9)):
                x, y = dims[:axis] + dims[axis+1:]
                B = np.zeros((x+y, x+y), dtype='i')
                B[:x, :x], B[x:, x:] = gram(x, s), gram(y, s)
                for _ in range(count):
                    h = frame(B, 3, s, rng)
                    for i, j in combinations(range(3), 2):
                        z = np.outer(h[:x, i], h[x:, j]) - np.outer(h[:x, j], h[x:, i])
                        for w in np.eye(dims[axis], dtype='i'):
                            rows.append(np.moveaxis(w[:, None, None]*z, 0, axis).ravel())
            matrix = np.stack(rows)
            assert matrix.shape == (81*d, 81*d) and rank(matrix) == 81*d
    print('Six square cubic extension matrices verified.', flush=True)

def cliff(n):
 h=n//2;d=1<<h
 c=np.zeros((n,d,d),dtype='i')
 for i in range(h):
  for j in range(d):
   x=j^(1<<i)
   c[2*i+(j>>i&1),x,j]=(-1)**bin(j% (1<<i)).count('1')
 if n%2:
  for j in range(d):c[-1,j,j]=(-1)**bin(j).count('1')
 return c
def null(a):
 x=a.copy()%127;r=0;piv=[]
 for j in range(x.shape[1]):
  js=np.flatnonzero(x[r:,j])
  if not len(js):continue
  i=js[0]+r
  x[[i,r]]=x[[r,i]]
  x[r]=x[r]*pow(int(x[r,j]),-1,127)%127
  v=x[:,j].copy();v[r]=0
  x=(x-v[:,None]*x[r])%127
  r+=1;piv.append(j)
 q=[j for j in range(x.shape[1]) if j not in piv]
 b=np.eye(x.shape[1],dtype='i')[q]
 b[:,piv]=-x[:r,q].T
 assert not (a@b.T%127).any()
 return b
def spin(n,k,r,seed=183):
 c=cliff(n);d=c.shape[1]
 i=[u for u in range(d) if bin(u).count('1')%2==k%2]
 j=[u for u in range(d) if bin(u).count('1')%2==0]
 rng=Random(seed)
 z=np.zeros((d,d),dtype='i')
 for _ in range(r):
  a=frame(gram(n,0),k,0,rng)
  q=np.eye(d,dtype='i')
  for u in a.T:q=q@np.einsum('i,ikl->kl',u,c)%127
  z+=q
 z=z[i,:][:,j];l=null(z.T);w=null(z)
 assert len(l)==len(j)-r
 v=[]
 from itertools import permutations
 for t in combinations(range(n),k):
  a=np.zeros((d,d),dtype='i')
  for p in permutations(t):
   q=np.eye(d,dtype='i')
   for u in p:q=q@c[u]
   h=sum(x>y for x,y in combinations(p,2))
   a+=(-1)**h*q
  v.append((l@a[i,:][:,j]@w.T).ravel())
 return rank(np.stack(v))
def tangent(s,n,k,r,seed=183):
 B=gram(n,s)
 rng=Random(seed);out=[]
 rows=list(combinations(range(n),k))
 for _ in range(r):
  a=frame(B,k,s,rng)
  # Lie algebra
  def det(v):
   from itertools import permutations
   y=np.zeros(len(rows),dtype='i')
   for p in permutations(range(k)):
    t=np.full(len(rows),(-1)**sum(x>z for x,z in combinations(p,2)),dtype='i')
    for j,h in enumerate(p):t=t*v[ix[:,j],h]%127
    y+=t
   return y%127
  ix=np.array(rows)
  w=det(a)
  b=np.zeros((n,k,len(rows)),dtype='i')
  for i in range(n):
   for j in range(k):
    f=a.copy();f[i,j]+=1;b[i,j]=det(f)-w
  c=np.einsum('ijr,lj->ilr',b,B@a)
  out.append(w)
  for i,j in combinations(range(n),2):out.append(c[i,j]+(2*s-1)*c[j,i])
  if s:
   for i in range(n):out.append(c[i,i])
 return rank(np.stack(out))

from math import comb
def D(s,n,k):return comb(n,k)-s*comb(n,k-2)
def T(s,n,k):return 1+k*(n-k)-k*(k+1-2*s)//2
def direct(d,pieces,tang=0,bound=0):
    # list of pairs (multiplicity,dimension). Merge no orbits for first estimate.
    b=sorted([(w,c) for c,w in pieces if c and w>1],reverse=True)
    if not b:return True
    M=b[0][0]
    for i,(w,c) in enumerate(b):
        d-=w*c
        budget=M*(M-1)//2 if not i else M*(w-1)
        if tang and w==tang and i:budget=min(budget,bound*tang*(tang-1)//2)
        if d+w <= budget:return False
    return True

def branches(s,N,k,r,fast=False,detail=False):
    m=N-2;n=N-1;j=k-1
    h=T(s,N,k);E=r*h-D(s,N,k);B=D(s,n,j)
    q=T(s,n,j)-k
    if q<=0:return 1
    u=(B-k*r+q-1+(14 if s else 0))//q
    delta=k*r+q*u-B
    if not s:
        b,a=divmod(delta,4) if N>=2*k+4 else (0,delta)
        groups=[(a,2,1),(b,2,4)]
    else:
        if delta<14 or (k==4 and N<2*k+4):return 1
        if N>=2*k+4:
            a=(-delta)%4;groups=[(a,2,3),((delta-3*a)//4,2,4)]
        else:
            b=(-delta)%3;groups=[((delta-8*b)//3,2,3),(b,3,8)]
    x=r-u;c=u-sum(a*b for a,b,h0 in groups)
    if min(c,x)<0:return 1
    assert sum(a*h0 for a,b,h0 in groups)==delta and all(a>=0 for a,b,_ in groups)
    g=N-2*k+s
    C=D(s,m,j-1)-u*j
    Q=T(s,m,j-1)-j
    if Q<=0:return 2
    e=(C-j*x//3-x//6+Q//2)//Q
    w=max(0,min(c,e))
    tc=T(s,m,j);td=T(s,m,j-1)
    left=D(s,m,j);right=D(s,m,j-1)
    # S cut. Projecting R pairs share one omission.
    def splitS(w,l0):
        z=(C-Q*w-l0)//j
        l=C-Q*w-j*z
        if min(w,c-w,z,l,x-z-2*l)<0:return False
        L=[(c-w,tc),(w,g+1),(x-z-2*l,k),(l,2*k-1),(z,1)]+[(a,b*tc-delta0) for a,b,delta0 in groups]
        R=[(c-w+z,j),(w,td),(l,1)]+[(a,b*j) for a,b,_ in groups]
        assert sum(a*b for a,b in L)==left and sum(a*b for a,b in R)==right
        return direct(left,L,tc,max(b for a,b,_ in groups)) and direct(right,R)
    if not splitS(w,min(x//6,C//4)):
        if fast:return 2
        if not any(splitS(w0,l0) for w0 in sorted({0,max(0,w-1),w,w+1,min(w+2,c),max(0,c//3)}) for l0 in [max(1,(C-Q*w0)//a) for a in [8,16,32,64]]+[x//a for a in (5,8,12,16,24,36)]+[4*j*j,9*j*j]):return 2
    # A cut and mixed descent. The A load is D+E, the S load is exact.
    a=x;f=0
    bg=[(i,b*g+al) for i,b,al in groups if i]
    while n>=2*k+1:
        m=n-1;g=n-2*k+1+s
        h0=T(s,m,k);h1=T(s,m,j)
        d0=D(s,m,k);d1=D(s,m,j)
        V=d0+E-a*h0-f
        assert a*T(s,n,k)+c*g+sum(i*z for i,z in bg)+f==D(s,n,k)+E
        Q=h0-g+1
        if Q<=0:return 3
        def splitA(y0,p0):
            v=max(0,((g-1)*y0+p0-V+Q//2)//Q)
            y=(V+v*Q-p0)//(g-1)
            p=V+v*Q-(g-1)*y
            if min(v,a-v,p,y,c-y-2*p)<0:return
            if not s and m==2*k:
                # Exterior middle degree has two irreducible halves.
                # Put ceil((a-v)/2) inside tangents in the larger list.
                # In the sibling v>0 guarantees a preceding larger type.
                if v==0 or d0//2-((a-v+1)//2-1)*h0<=h0*(h0-1)//2:return
            H=[(v,h1),(c-y-2*p,g),(p,2*g-1)]+bg
            R=[(a-v,k),(y,1)]
            assert sum(i*z for i,z in H+R)==d1
            if not direct(d1,H+R):return
            if s and m%2:
                # odd S' uses the even quotient for the heavy prefix.
                F=D(1,m-1,j-1)
                M=max([w for i,w in H if i]+[k])
                # T loses j, a single projected cone loses <=1, paired cones lose <=3
                loss=j*v+(c-y-2*p)+3*p+sum(i*z for i,z in bg)
                gap=d1-sum(i*z for i,z in H)
                # projected rank >= min(projected load, D_even-M^2)
                if loss+M*j>=F or gap<min(F+2*M*M, 2*M*M if loss+M*j+M*M<F else F+2*M*M):
                    if bg or h1<=2*g or v*j+(j-1)**2>F:return
                    q1=T(1,m-1,j)
                    if v*q1+(0 if j==3 else q1*(q1-1)//2)>d1-F:return
            return a-v,v+y,f+p
        ok=splitA(c//3,c//6)
        if not ok and not fast:
            for e1,e2 in [(1,2),(1,4),(2,1),(3,1),(4,1),(5,1),(7,1),(9,1),(12,1),(16,1),(20,1),(30,1)]:
                ok=splitA(e1*c//(e1+e2+1),e2*c//(2*(e1+e2+1)))
                if ok:break
        if not ok:return 3
        a,c,f=ok;bg=[];n-=1
        if detail:print(n,a,c,f)
        if not s and n==2*k:
            assert g-1==1 and d0%2==0
            assert d0//2-((a+1)//2-1)*h0>h0*(h0-1)//2
            return 0 if c+f>=max(E,0) else 4
        if not (s and n%2) and direct(d0,[(a,h0),(c,g-1)]) and f>=max(E,0):return 0
        if fast:return 4
    return 4

def decide(s,N,k,fast=False):
    t=T(s,N,k);r,d=divmod(D(s,N,k),t)
    # A perfect format has one distinct critical order.
    lower=branches(s,N,k,r,fast)
    return lower if d==0 else max(lower,branches(s,N,k,r+1,fast))

MIX=defaultdict(list)
PURE=set()

def loss(s,b):
    if b==0:return 0
    assert b>=2 and (s or b>=4)
    return 2*b*(b-1)-(b-1 if s else 3*b)

def finish3(s,d,V,P,C,G,R,Z,L,E=0,diag=False):
    # V tangents, P paired projected cones, C ordinary projected cones,
    # G enlarged U cones, R cofactors, Z lines, L cofactor pairs
    # all in degree 3.
    t=T(s,d,3); B=D(s,d,3)
    if diag:print('3prefix',d,V,P,C,G,R,Z,L,E,'proxygap',B//t-V-P-C-G)
    assert d>=24 and not (s and d%2)
    a=d-6+s
    load=V*t+P*(2*a-1)+C*a+G*(d-4)+R*4+Z+L*7
    # G describes full isotropic exterior cones, sometimes larger than original.
    # Charge the increased width also for every later insertion.
    if V*t>B or Z<max(0,E):return 1
    E=load-B
    if Z<E:return 1
    if (V+P+C+(G if s else 0))*t<=B:
        if not s and G and B-(V*t+P*(2*a-1)+C*a+G*(d-4))+(d-4)<=t*(d-5):return 2
    else:
        h=B-V*t
        for i,w in [(P,2*a-1),(G,d-4),(C,a)]:
            if not i:continue
            h-=i*w
            if h+w<=t*(w-1):return 2
    if L and R*4+Z-E+7<=6*t:return 3
    if R and Z-E+4<=3*t:return 3
    return 0

def cluster_image(s,N,u,x,bs,Es):
    # Remove one common-line group after another. Before each
    # subsequent cut replace older cones by their full extensions.
    n=N-1
    V=u-sum(bs)
    L=Z=G=0
    R=x
    for i in range(max(1,len(bs))):
        b=bs[i] if bs else 0
        tail=bs[i+1:]
        n-=1
        if 2*(b+sum(tail))+2*len(tail)+10>n:return False
        dim=D(s,n,2)
        B=dim if not b else (n-2*b)*(n-2*b-1)//2
        assert dim-B==b*T(s,n,2)-loss(s,b)
        # Project all remaining packets first. Each contributes 3b' rows.
        # Use disjoint supports, then §2 with the indicated largest size.
        reserve=2*max([3]+[3*h for h in tail])
        avail=B-3*V-G-3*sum(tail)
        z,out=divmod(avail-reserve,3);out+=reserve
        if z<0:return False
        if i==0:
            L=out
            R-=2*L
        else:
            Z-=out
        if R<z or Z<0:return False
        Z+=z
        R-=z
        G+=b
        # Enlarge the G cones, paying extra with available lines.
        Z-=b*(1-s)
        if Z<max(0,Es):return False
        assert V*T(s,n,3)+G*(n-4)+sum(h*T(s,n,3)-loss(s,h) for h in tail)+4*R+7*L+Z==D(s,n,3)+Es
    for e in range(7):
        d=n-e
        if not (s and d%2) and finish3(s,d,V,0,0,G,R,Z,L,Es)==0:return True
        if d<28:break
        budget=D(s,d-1,2)-3*V-G
        z=(budget-3)//3
        out=budget-z*3
        if min(z,R-z,Z-out-max(0,Es))<0:break
        R-=z;Z+=z-out
    return False

def cubside(s,m,v,c,p,b,delta,r,y,diag=False):
    # widths c single (m-6+s), p paired, b W (m-6+s) plus delta extras
    assert v*T(s,m,3)+c*(m-6+s)+p*(2*(m-6+s)-1)+b*(m-6+s)+delta+r*4+y==D(s,m,3)
    if b and 2*b+12>m:return False
    if not b and not (s and m%2) and finish3(s,m,v,p,c,0,r,y,0)==0:return True
    if b and s and m%2:return False
    Lpairs=0
    for e in range(1,7):
        d=m-e
        if d<24:break
        q=delta if e==1 else 0
        budget=D(s,d,2)-3*v-c-2*p-b-q
        if budget<3:break
        # W contributes b+delta columns on the first cut.
        # Odd target detector holds also for this cluster.
        z=(budget-3)//3
        lines=budget-3*z
        if b and e==1:
            need=max(2*(b+delta),6)
            z=(budget-need)//3
            lines=budget-3*z
        pairs=max(0,lines-y)
        if min(z,r-z-2*pairs)<0:break
        y+=z-lines+pairs
        r-=z+2*pairs
        Lpairs+=pairs
        L=[(v+z,3),(c+(b if not q else 0),1),(p,2),(int(bool(q)),q+b)]
        assert sum(i*h for i,h in L)+lines==D(s,d,2)
        if not q and not direct(D(s,d,2),L):break
        if q:assert q+b>3 and lines>=2*(q+b)
        assert y>=0
        assert v*T(s,d,3)+(c+b)*(d-6+s)+p*(2*(d-6+s)-1)+r*4+y+7*Lpairs==D(s,d,3)
        if not (s and d%2) and finish3(s,d,v,p,c,b,r,y,Lpairs,diag=diag)==0:return True
    return False

def A1(s,N,u,x,b,delta,E,diag=False):
    n=N-1;g=N-8+s;a=x;c=u-b;f=0
    while n>=25:
        m=n-1;g=n-7+s
        t=T(s,m,4)
        Q=t-g+1
        V=D(s,m,4)+E-a*t-f
        assert a*T(s,n,4)+c*g+b*g+delta+f==D(s,n,4)+E
        def get():
            vmin=max(0,-(V//Q))
            vmax=min(a,(c*(g-1)-V)//Q)
            cand=[]
            for v in list(range(vmin,min(vmin+20,vmax+1)))+list(range(max(vmin+20,vmax-8),vmax+1)):
                m0=V+Q*v
                hi=min(m0//(g-1),c)
                lo=max(0,-((c-2*m0)//(2*g-3)))
                for yy in range(lo,hi+1):
                    pp=m0-(g-1)*yy
                    h=c-yy-2*pp
                    if min(yy,pp,h)<0:continue
                    if pp==0 or v%4==0 or h<2*g or yy==hi:
                        cand.append(((-yy-h//4 if s and N==100 and n<=62 else 2*pp-h-yy//8),v,yy,pp,h))
            for _,v,y,p,h in sorted(cand,reverse=True):
                if cubside(s,m,v,h,p,b,delta,a-v,y):return a-v,v+y,f+p
        nxt=get()
        if not nxt:
            if diag:print('fails A',n,a,c,f,b,delta)
            return n
        a,c,f=nxt;n-=1;b=delta=0
        if diag:print('A',n,a,c,f)
        if not (s and n%2) and f>=max(0,E):
            if any(a<=aa and a+c<=aa+cc for aa,cc in MIX.get((s,n),())) or direct(D(s,n,4),[(a,t),(c,g-1)]) or (a+c)*t<=D(s,n,4) and ((s,n,4,0) in PURE or not decide(s,n,4)):
                return 0
    return 24

def multi(s,N,r,diag=False):
    from itertools import combinations_with_replacement
    n=N-1;t=T(s,N,4)
    B=D(s,n,3);q=T(s,n,3)-4
    E=r*t-D(s,N,4)
    best=-2
    for length in range(5):
      for zz in combinations_with_replacement(range(2 if s else 4,min(26,(n-15)//2+1)),length):
        bs=tuple(reversed(zz))
        b=sum(bs)
        if 2*b+20>N:continue
        delta=sum(loss(s,h) for h in bs)
        u=-((4*r-B-delta-min(0,E))//q)
        Es=4*r+u*q-B-delta
        if Es>max(0,E):continue
        if b>u or u>r:continue
        assert min(0,E)<=Es<=max(0,E)
        if not cluster_image(s,N,u,r-u,bs,Es):
            best=max(-1,best);continue
        z=A1(s,N,u,r-u,b,delta,E-Es,False)
        if not z:
            if diag:print('solved',s,N,r,bs,u,Es,flush=True)
            return 0
        best=z if best<1 else min(z,best)
        if z<=46:return best
        if length>=2:return best
    return best


ENGINE=r'''
#undef NDEBUG
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <assert.h>
extern void cblas_sgemm(int,int,int,int,int,int,float,const float*,int,const float*,int,float,float*,int);
enum { P=127, MAXN=512, MAXK=16, BS=256 };
typedef float F;
static int mod(int a){ a%=P;return a>63?a-P:(a< -63?a+P:a); }
static int inv(int a){static int tab[127];a=mod(a);int h=a+63;if(!tab[h]){int b=1;for(int j=1;j<=125;j++)b=mod(b*a);tab[h]=b;}return tab[h];}
static inline void reduce(F *a,int n){for(int i=0;i<n;i++)a[i]-=__builtin_nearbyintf(a[i]*(1.f/P))*P;}
static void swaprow(int n,F *a,F *b){for(int j=0;j<n;j++){F t=b[j];b[j]=a[j];a[j]=t;}}
static void gemm(int h,int w,int s,F *a,int u,F *b,int v,F *c,int d){
 if(h*w==0)return;
 cblas_sgemm(101,111,111,h,w,s,-1.f,a,u,b,v,1.f,c,d);
 for(int i=0;i<h;i++)reduce(c+d*i,w);
}
// row echelon reduction of first q columns. For a rank lower bound a missing pivot may be skipped.
static int echelon(int n,int m,int q,F *X){
 assert(q<=m && (long long)n*m<500000000);
 int r=0;
 for(int j=0;j<q&&r<n;){
  int bs=m>3300?BS:96;
  int d=q-j<bs?q-j:bs;
  int t=n-r<d+8?n-r:d+8;
  F Y[(BS+8)*BS],A[BS*BS];
  for(int i=0;i<t;i++)memcpy(Y+i*d,X+(i+r)*m+j,4*d);
  int b=0;
  for(int l=0;l<d&&b<t;l++){
   int i=b;
   while(i<t&&!mod(Y[i*d+l]))i++;
   if(i==t)continue;
   if(i!=b){swaprow(m,X+(i+r)*m,X+(b+r)*m);swaprow(d,Y+i*d,Y+b*d);}
   int v=inv(Y[b*d+l]);
   for(int h=0;h<d;h++)A[b*d+h]=0;
   A[b*d+b]=v;
   // Y stores elimination multipliers in earlier pivot columns
   for(int h=0;h<b;h++){
    int f=mod(v*Y[b*d+h]);
    for(int a=0;a<=h;a++)A[b*d+a]-=f*A[h*d+a];
   }
   reduce(A+b*d,b);
   F *u=Y+b*d;
   for(int h=l+1;h<d;h++)u[h]=mod(mod(u[h])*v);
   for(int h=b+1;h<t;h++){
    F *z=Y+h*d;int f=mod(z[l]);z[b]=f;
    for(int a=l+1;a<d;a++)z[a]-=f*u[a];
   }
   b++;
  }
  if(!b){j+=d;continue;}
  // A solves the triangular part of pivot rows. Finish the upper solve in panels.
  if(b<d && t<n-r){ // cheap restart for atypical panels
      for(int l=0;l<d&&r<n;l++){
     int i=r;while(i<n&&!X[i*m+j+l])i++;if(i==n)continue;
     if(i!=r)swaprow(m,X+i*m,X+r*m);
     F *u=X+r*m+j+l;
     int v=inv(u[0]);for(int a=0;a<m-j-l;a++)u[a]=mod(v*u[a]);
     for(i=r+1;i<n;i++){F *z=X+i*m+j+l;int f=z[0];for(int a=0;a<m-j-l;a++)z[a]-=f*u[a];reduce(z,m-j-l);}
     r++;
    }
    j+=d;continue;
  }
  if(r+b<n && m>j+d){
   // Solve the pivot submatrix on the right hand side by direct inversion.
   // The ending short panel can have nonconsecutive pivots.
   if(b!=d){
    for(int l=0;l<d&&r<n;l++){
     int i=r;while(i<n&&!X[i*m+j+l])i++;if(i==n)continue;
     if(i!=r)swaprow(m,X+i*m,X+r*m);
     F *u=X+r*m+j+l;
     int v=inv(u[0]);for(int a=0;a<m-j-l;a++)u[a]=mod(v*u[a]);
     for(i=r+1;i<n;i++){F *z=X+i*m+j+l;int f=z[0];for(int a=0;a<m-j-l;a++)z[a]-=f*u[a];reduce(z,m-j-l);}
     r++;
    }
    j+=d;continue;
   }
   for(int i=b-1;i>=0;i--){
    F *u=A+i*d;
    for(int h=i+1;h<b;h++){
     int f=Y[i*d+h];
     for(int a=0;a<b;a++)u[a]-=f*A[h*d+a];
    }
    reduce(u,b);
   }
   int w=m-j-d;
   F *T=malloc(4*b*w);
   cblas_sgemm(101,111,111,b,w,b,1.f,A,d,X+r*m+j+d,m,0.f,T,w);
   reduce(T,b*w);
   gemm(n-r-b,w,b,X+(r+b)*m+j,m,T,w,X+(r+b)*m+j+d,m);
   free(T);
  }
  j+=d;r+=b;
 }
 return r;
}
typedef struct {int a[MAXK];} Row;
static Row *rows[4096];
typedef struct {
 int start,width,slot,free;
 int X[MAXN][MAXK], der[MAXN][MAXK],sg[MAXK][MAXK];
} Frame;
int N,K,S,H,level,M,weights[MAXN],bad[MAXN][MAXN],nc[4096],good[MAXN],extra[MAXN];
uint32_t state;
static int rnd(void){state^=state<<13;state^=state>>17;state^=state<<5;return state%127-63;}
static int sign(int i){return S&&i%2?-1:1;}
static int pair(int i){int base=i<H?0:((level==2&&i>=2*H)?2*H:H);
 int top=i<H?H:((level==2&&i<2*H)?2*H:N);
 int j=base+((i-base)^1);return j<top?j:i;}
int setup(Frame *f,int start,int end,int kind){
 memset(f,0,sizeof(Frame));
 f->start=start;
 int slot=0;
 f->free=kind==0;
 f->slot=kind;
 if(kind){
  for(int a=0;a<K;a++)for(int i=(kind==1?0:H);i<(kind==1?H:2*H);i++) f->der[i][a]=++slot;
 }else{
  slot=1;
  for(int i=2*K;i<N;i++)for(int a=0;a<K;a++) f->der[i][a]=++slot;
  for(int a=0;a<K;a++)for(int b=0;b<=a-1+S;b++) f->sg[a][b]=++slot;
 }
 assert(end-start>=2*K);
 for(int a=0;a<K;a++)f->X[start+2*a][a]=1;
 for(int i=start+2*K;i<end;i++)for(int a=0;a<K;a++)f->X[i][a]=rnd();
 for(int a=0;a<K;a++)for(int b=0;b<=a;b++){
  int dot=0;
  for(int i=start+2*K;i<end;i++) dot+=sign(i)*f->X[i][a]*f->X[pair(i)][b];
  int u=a==b?(S?rnd():mod(-64*mod(dot))):rnd();
  f->X[start+2*a+1][b]=u;
  if(a!=b)f->X[start+2*b+1][a]=mod((S?1:-1)*(u+dot));
 }
 return f->width=slot;
}
static void put(F *out,int index,int val){if(index)out[index-1]+=val;}
static void gen(Frame *f,Row *row,F *out){
 int A[MAXK][2*MAXK]; int det=1;
 for(int i=0;i<K;i++)for(int j=0;j<K;j++){
  A[i][j]=f->X[row->a[i]][j];A[i][j+K]=(i==j);
 }
 int rank=0,miss=-1;
 for(int j=0;j<K;j++){
  int h=rank;while(h<K&&!A[h][j])h++;
  if(h==K){if(miss!=-1)return;miss=j;continue;}
  if(h!=rank){
   for(int l=0;l<2*K;l++){int z=A[h][l];A[h][l]=A[rank][l];A[rank][l]=z;}
   det=-det;
  }
  int p=A[rank][j],v=inv(p);
  det=mod(det*p);
  for(int l=0;l<2*K;l++)A[rank][l]=mod(A[rank][l]*v);
  for(int i=0;i<K;i++)if(i!=rank){
   int x=A[i][j];for(int l=0;l<2*K;l++)A[i][l]=mod(A[i][l]-x*A[rank][l]);
  }
  rank++;
 }
 if(miss!=-1 && (K-1-miss)%2)det=-det;
 if(f->free&&miss==-1)out[0]=det;
 for(int h=0;h<K;h++){
  int i=row->a[h];
  for(int a=0;a<K;a++){
   int cf=miss==-1?A[a][K+h]:mod((a==miss?1:-A[a-(a>miss)][miss])*A[K-1][K+h]);
   cf=mod(cf*det);
   if(!cf)continue;
   put(out,f->der[i][a],cf);
   if(f->free&&i<2*K&&(i%2)){
    int b=i/2;
    if(b>a||(b==a&&S))put(out,f->sg[b][a],cf);
    else if(a>b)put(out,f->sg[a][b],S?cf:-cf);
    // B_ba = free for b>a. If b<a, B_ba = +/- B_ab - dot_ba.
    if(b<a||(!S&&b==a)){
     for(int j=2*K;j<N;j++){
      int u=-cf*sign(j);
      put(out,f->der[j][b],mod(u*f->X[pair(j)][a]));
      if(b!=a)put(out,f->der[pair(j)][a],mod(u*f->X[j][b]));
     }
    }
   }
  }
 }
}
static int cone(Frame *f){
 setup(f,0,N,0);
 int slot=1; // radial
 memset(f->der,0,sizeof(f->der));memset(f->sg,0,sizeof(f->sg));
 for(int i=2*K;i<N;i++)f->der[i][K-1]=++slot;
 if(S)f->sg[K-1][K-1]=++slot;
 return f->width=slot;
}
static int process(int r,int b,int fixed,int extraFree,int doUpper,int verbose){
 Frame *all=calloc(2*b+r+4,sizeof(Frame));
 int count=0,q=0,l=0,s=0;
 // r full tangents, b restricted per side, fixed coordinate triples per side.
 for(int i=0;i<r/M;i++)q+=setup(all+count++,0,N,0);
 if(!level)for(int i=0;i<b/M;i++)q+=cone(all+count++);
 for(int side=1;side<=level;side++)
 for(int i=0;i<(b-fixed)/M;i++)q+=setup(all+count++,side==1?H:0,side==1?N:H,side);
 if(!level)for(int i=0;i<b%M;i++)l+=cone(all+count++);
 for(int i=0;i<r%M;i++)l+=setup(all+count++,0,N,0);
 for(int side=1;side<=level;side++)
 for(int i=0;i<(b-fixed)%M;i++)l+=setup(all+count++,side==1?H:0,side==1?N:H,side);
 if(doUpper)s=extraFree?setup(all+count++,0,N,0):setup(all+count++,H,N,1);
 int tot=0;
 for(int i=0;i<M;i++)tot+=nc[i];
 int w=l+s;
 assert((long long)w*w<500000000);
 int left=tot-q*M;
 if(left<l||(left>w&&(level||!b))||left<0){printf("budget %d %d %d\n",left,l,w);return 1;}
 F *Y=malloc(4UL*(left+500)*w);
 int z=0;
 for(int c=0;c<M;c++){
  int n=nc[c],m=q+w;
  assert(n>0 && m>0 && (long long)m*n<500000000);
  if(n<q){printf("small %d %d\n",n,q);return 1;}
  F *X=calloc((size_t)n*m,4);
  for(int a=0,offset=0;a<count;offset+=all[a++].width)
   for(int i=0;i<n;i++)gen(all+a,rows[c]+i,X+i*m+offset);
  reduce(X,n*m);
  uint32_t sh=761;
  for(int i=n-1;i>0;i--){sh=sh*1664525u+1013904223u;int h=sh%(i+1);if(h!=i)swaprow(m,X+i*m,X+h*m);}
  int rank=echelon(n,m,q,X);
  if(rank!=q){printf("short %d %d %d %d\n",c,n,q,rank);return 1;}
  for(int i=q;i<n;i++)memcpy(Y+(z++)*w,X+i*m+q,4*w);
  free(X);
 }
 assert(z==left);
 int rank=echelon(z,w,l,Y);
 if(rank!=l){printf("lower %d %d %d\n",z,l,rank);return 1;}
 for(int i=l;i<z;i++)memmove(Y+(i-l)*s,Y+i*w+l,4*s);
 int u=s?echelon(z-l,s,s,Y):0; if((level||!b)&&u!=z-l){printf("upper %d %d\n",u,z-l);return 1;}
 free(Y);free(all);
 if(verbose)printf("ok %d %d %d %d %d %d %d %d %d %d\n",S,N,K,level,r,b,M,q,z,w);
 return 0;
}
static void enumerate(int j,int start,Row row,int w){
 if(j<K){
  for(int i=start;i<=N-K+j;i++){
   if(!level&&S&&i/2<j) continue;
   row.a[j]=i;enumerate(j+1,i+1,row,w+weights[i]);
  }
  return;
 }
 if(level){
  int a=row.a[0],b=row.a[1],c=row.a[2];
  if(a>=H)return;
  if(level==2&&(c<H||b>=2*H||(c>=2*H&&b<H)))return;
  if(b>=H&&bad[b][c])return;
  if(level==2&&b<H&&bad[a][b])return;
  if(S&&level==1&&c<H&&((a==0&&b==1)||(a==0&&b==2&&c==3)||(a==1&&b==2&&c==3)))return;
 }
 w%=M;
 if(!(nc[w]%512))rows[w]=realloc(rows[w],(nc[w]+512)*sizeof(Row));
 rows[w][nc[w]++]=row;
}
typedef struct { int n; F *x; } Rect;
static int hist[13][4096], chosen[13], width[13], top,tanwidth;
static Frame *samples;
static Rect nested(int a,int c){
 int q=chosen[a]*tanwidth, w=width[a], rem=w-q;
 Rect out;
 int n;
 F *X;
 if(a==top){
  n=nc[c];
  X=calloc((size_t)n*w,4);
  for(int off=0;off<w;off+=tanwidth){
    Frame *fa=samples+off/tanwidth;
    for(int i=0;i<n;i++)gen(fa,rows[c]+i,X+i*w+off);
  }
  reduce(X,n*w);
 }else{
  Rect y=nested(a+1,c),z=nested(a+1,c+(1<<a));
  n=y.n+z.n;
  X=realloc(y.x,(size_t)n*w*4);
  if(z.n*w)memcpy(X+y.n*w,z.x,(size_t)z.n*w*4);
  free(z.x);
 }
 assert(n>=q && w>=q && (long long)n*w<400000000);
 uint32_t sh=761;
 for(int i=n-1;i>0;i--){sh=sh*1664525u+1013904223u;int h=sh%(i+1);if(h!=i)swaprow(w,X+i*w,X+h*w);}
 int rank=echelon(n,w,q,X);
 if(rank!=q){printf("short nest %d %d %d %d %d\n",a,c,n,q,rank);exit(1);}
 out.n=n-q;
 if(rem)for(int i=0;i<n-q;i++)memmove(X+i*rem,X+(q+i)*w+q,4*rem);
 out.x=realloc(X,4UL*(1+(n-q)*rem));
 return out;
}
static int tower(int r,int plus,int slack){
 top=0;while((1<<top)<M)top++;
 assert(1<<top==M && M<=4096 && top>0 && slack>0);
 samples=calloc(300,sizeof(Frame));
 tanwidth=setup(samples,0,N,0);
 int reps=0,used=0;
 for(int c=0;c<M;c++)hist[top][c]=nc[c];
 for(int a=top;a>=0;a--){
   int d=1<<a,mn=200000000;
   for(int c=0;c<d;c++){
     if(a<top)hist[a][c]=hist[a+1][c]+hist[a+1][c+d];
     if(hist[a][c]<mn)mn=hist[a][c];
   }
   int room=(mn-slack)/tanwidth-used/d;
   if(room<0)room=0;
   int b=a?room:r-used;
   assert(b>=0 && b*d+used<=r);
   chosen[a]=b;
   reps+=b;
   used+=b*d;
 }
 width[0]=(chosen[0]+plus)*tanwidth;
 for(int a=1;a<=top;a++)width[a]=width[a-1]+chosen[a]*tanwidth;
 assert(reps+plus<300 && reps>0 && used==r);
 for(int i=1;i<reps+plus;i++)setup(samples+i,0,N,0);
 Rect z=nested(0,0);
 if(plus){
   int u=echelon(z.n,tanwidth,tanwidth,z.x);
   if(u!=z.n){printf("tower upper %d %d\n",u,z.n);return 1;}
 }else assert(!z.n);
 free(z.x);free(samples);
 printf("ok %d %d %d 3 %d 0 %d %d %d %d\n",S,N,K,r,M,used,z.n,reps);
 return 0;
}

int main(){
 int r,b,f,upper,seed;
 while(scanf("%d%d%d%d%d%d%d%d%d%d%d",&S,&N,&K,&level,&H,&r,&b,&f,&M,&upper,&seed)==11){
  assert(N<MAXN&&K<MAXK&&M<=4096&&M>0);
  int nest=(level==3),slack=0;
  if(nest){level=0;slack=H;H=0;}
  state=seed;
  memset(bad,0,sizeof(bad));
  for(int i=0;i<N;i++){assert(scanf("%d",weights+i)==1);assert(weights[i]>=0&&weights[i]<M);}
  for(int i=0;i<N;i++)assert((weights[i]+weights[pair(i)])%M==0);
  for(int i=0;i<level*f;i++){
   int x,y,z;
   assert(scanf("%d%d%d",&x,&y,&z)==3);
   assert(0<=x&&z<N&&x<y&&y<z&&pair(x)!=y&&pair(y)!=z&&pair(x)!=x&&pair(y)!=y&&pair(z)!=z);
   assert((i<f&&x>=H&&z<(level==1?N:2*H))||(i>=f&&z<H));
   assert(!bad[x][y]&&!bad[x][z]&&!bad[y][z]);
   bad[x][y]=bad[x][z]=bad[y][z]=1;
  }
  for(int i=0;i<M;i++)nc[i]=0;
  enumerate(0,0,(Row){{0}},0);
  double tt=clock();
  int res=nest?tower(r,upper,slack):process(r,b,f,level==0,upper,1);
  if(res)printf("FAIL %d %d %d %d %d\n",S,N,K,level,M);
  fprintf(stderr,"%.3f seconds\n",(clock()-tt)/CLOCKS_PER_SEC);
  fflush(stdout);
  if(res)return 1;
 }
}

'''
PLANS='''
0 19 8 0 0 1426 0 0 43 1 4367 13 30 1 42 15 28 20 23 6 37 9 34 2 41 18 25 16 27 0
0 10 3 0 0 7 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0
0 11 3 0 0 8 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0
0 12 3 0 0 10 0 0 1 0 4367 0 0 0 0 0 0 0 0 0 0 0 0
0 13 3 0 0 11 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0 0 0
0 14 3 0 0 13 0 0 1 0 4367 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 15 3 0 0 14 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 16 3 0 0 16 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 17 3 0 0 18 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 18 3 0 0 20 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 19 3 0 0 22 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 20 3 0 0 24 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 21 3 0 0 27 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 22 3 0 0 29 0 0 29 1 4367 7 22 6 23 2 27 14 15 12 17 5 24 11 18 8 21 3 26 10 19 4 25
0 23 3 0 0 32 0 0 31 1 4367 9 22 11 20 2 29 13 18 8 23 15 16 4 27 10 21 1 30 6 25 5 26 0
0 24 3 0 0 34 0 0 17 1 4367 5 12 3 14 6 11 2 15 8 9 1 16 4 13 7 10 1 16 4 13 3 14 5 12
0 25 3 0 0 37 0 0 18 1 4367 3 15 8 10 7 11 9 9 4 14 1 17 6 12 2 16 5 13 5 13 9 9 7 11 0
0 26 3 0 0 40 0 0 20 1 4367 8 12 7 13 6 14 4 16 5 15 1 19 9 11 2 18 10 10 3 17 1 19 8 12 9 11
0 27 3 0 0 43 0 0 21 1 4367 2 19 7 14 6 15 9 12 5 16 4 17 10 11 8 13 1 20 3 18 5 16 8 13 1 20 0
0 28 3 0 0 46 0 0 23 1 4367 9 14 2 21 7 16 8 15 11 12 10 13 5 18 4 19 3 20 1 22 6 17 11 12 10 13 2 21
0 29 3 0 0 50 0 0 25 1 4367 10 15 9 16 4 21 6 19 1 24 2 23 5 20 11 14 8 17 12 13 7 18 3 22 10 15 8 17 0
0 30 3 0 0 53 0 0 26 1 4367 13 13 7 19 3 23 4 22 2 24 1 25 10 16 9 17 11 15 8 18 6 20 5 21 12 14 2 24 6 20
0 31 3 0 0 56 0 0 28 1 4367 9 19 14 14 5 23 13 15 1 27 8 20 6 22 7 21 11 17 3 25 10 18 2 26 12 16 4 24 1 27 0
0 32 3 0 0 60 0 0 30 1 4367 0 0 12 18 13 17 9 21 1 29 4 26 2 28 3 27 14 16 6 24 7 23 10 20 11 19 8 22 5 25 11 19
0 33 3 0 0 64 0 0 32 1 4367 1 31 14 18 10 22 15 17 6 26 11 21 12 20 2 30 16 16 4 28 13 19 5 27 7 25 9 23 3 29 8 24 0
0 34 3 0 0 68 0 0 33 0 4367 13 20 1 32 8 25 6 27 16 17 15 18 7 26 4 29 2 31 11 22 12 21 14 19 10 23 3 30 5 28 9 24 8 25
0 35 3 0 0 71 0 0 35 1 4367 13 22 3 32 8 27 4 31 15 20 10 25 7 28 1 34 5 30 9 26 17 18 16 19 12 23 2 33 14 21 6 29 11 24 0
0 36 3 0 0 75 0 0 25 1 4367 6 19 1 24 8 17 10 15 3 22 11 14 12 13 4 21 9 16 5 20 2 23 7 18 1 24 8 17 4 21 7 18 10 15 11 14
0 37 3 0 0 80 0 0 39 1 4367 15 24 3 36 7 32 17 22 5 34 2 37 9 30 13 26 8 31 18 21 12 27 14 25 1 38 11 28 4 35 16 23 10 29 6 33 0
0 38 3 0 0 84 0 0 41 1 4367 1 40 19 22 10 31 18 23 8 33 5 36 20 21 6 35 3 38 14 27 2 39 4 37 9 32 7 34 16 25 13 28 15 26 17 24 11 30
0 39 3 0 0 88 0 0 44 1 4367 7 37 1 43 18 26 12 32 8 36 14 30 19 25 0 0 3 41 21 23 15 29 16 28 4 40 5 39 9 35 13 31 6 38 17 27 11 33 0
0 40 3 0 0 93 0 0 46 1 4367 8 38 0 0 21 25 20 26 18 28 12 34 5 41 3 43 11 35 22 24 14 32 16 30 2 44 13 33 10 36 7 39 6 40 19 27 17 29 4 42
0 41 3 0 0 97 0 0 48 1 4367 24 24 6 42 17 31 7 41 2 46 14 34 5 43 11 37 3 45 19 29 1 47 23 25 13 35 15 33 4 44 18 30 21 27 12 36 16 32 9 39 0
0 42 3 0 0 102 0 0 50 1 4367 6 44 4 46 20 30 7 43 19 31 16 34 18 32 0 0 10 40 11 39 12 38 1 49 22 28 9 41 21 29 14 36 8 42 3 47 23 27 17 33 2 48
0 43 3 0 0 107 0 0 53 1 4367 5 48 17 36 26 27 14 39 21 32 1 52 19 34 15 38 2 51 12 41 3 50 20 33 10 43 7 46 25 28 24 29 13 40 18 35 23 30 16 37 11 42 0
0 44 3 0 0 112 0 0 37 1 4367 14 23 9 28 12 25 4 33 10 27 1 36 18 19 2 35 6 31 7 30 13 24 5 32 17 20 11 26 16 21 8 29 3 34 15 22 8 29 14 23 3 34 17 20
0 35 3 1 27 67 4 4 33 1 4367 8 25 1 32 13 20 15 18 6 27 10 23 16 17 11 22 12 21 2 31 9 24 3 30 4 29 0 12 21 2 31 7 26 1 32 27 29 31 28 30 31 30 32 33 28 29 32
0 36 3 1 27 70 5 4 35 1 4367 13 22 16 19 8 27 3 32 4 31 12 23 5 30 2 33 10 25 11 24 9 26 1 34 6 29 0 12 23 17 18 15 20 8 27 0 27 29 34 28 30 34 28 32 33 27 30 33
0 37 3 1 27 73 7 7 24 1 4367 5 19 3 21 4 20 1 23 7 17 2 22 11 13 8 16 9 15 6 18 12 12 10 14 9 15 0 12 12 9 15 2 22 11 13 10 14 27 29 34 31 34 35 29 31 36 29 32 33 28 34 36 28 31 33 28 32 35
0 38 3 1 27 76 8 8 25 1 4367 12 13 1 24 3 22 11 14 9 16 8 17 2 23 5 20 7 18 6 19 10 15 4 21 3 22 0 2 23 11 14 6 19 9 16 1 24 0 30 32 33 29 31 34 28 34 35 28 31 33 29 32 36 27 31 35 27 30 34 28 30 36
0 39 3 1 27 79 9 9 26 1 4367 6 20 8 18 10 16 7 19 12 14 0 0 1 25 4 22 2 24 3 23 9 17 5 21 11 15 0 11 15 8 18 2 24 5 21 10 16 1 25 27 34 38 29 36 38 30 33 37 29 32 34 28 31 36 28 33 35 28 30 34 27 32 33 32 35 37
0 40 3 1 27 82 11 11 27 1 4367 2 25 11 16 10 17 4 23 3 24 12 15 8 19 5 22 1 26 6 21 7 20 13 14 9 18 0 12 15 11 16 7 20 10 17 6 21 3 24 0 29 31 35 30 31 37 27 36 37 28 30 35 34 36 38 30 32 36 29 34 37 32 35 38 29 32 33 27 29 38 27 31 33
0 41 3 1 27 85 12 12 28 1 4367 12 16 6 22 14 14 9 19 8 20 1 27 2 26 11 17 10 18 7 21 4 24 13 15 3 25 0 5 23 6 22 4 24 13 15 1 27 2 26 8 20 28 36 37 29 32 36 33 37 39 30 33 40 31 35 39 30 32 35 27 35 40 30 36 38 28 29 38 28 31 33 29 35 37 32 38 40
0 42 3 1 27 88 14 14 29 1 4367 3 26 8 21 12 17 6 23 14 15 7 22 2 27 9 20 10 19 4 25 1 28 5 24 13 16 0 7 22 14 15 1 28 9 20 11 18 2 27 4 25 0 27 29 33 28 35 40 28 34 38 27 35 39 33 35 38 36 37 40 27 31 36 30 32 34 30 31 35 34 35 37 28 29 39 28 31 33 31 34 39 30 36 39
0 43 3 1 27 91 16 15 30 1 4367 13 17 8 22 12 18 1 29 9 21 14 16 11 19 7 23 5 25 4 26 3 27 15 15 6 24 0 3 27 2 28 11 19 6 24 8 22 4 26 1 29 10 20 30 31 34 28 36 39 28 34 37 33 36 37 27 40 42 33 38 42 30 36 41 32 38 39 27 31 37 29 38 41 27 32 33 29 37 42 32 35 42 27 29 34 33 35 39
0 44 3 1 27 94 18 17 31 1 4367 15 16 9 22 10 21 12 19 2 29 5 26 3 28 13 18 4 27 1 30 8 23 11 20 14 17 0 11 20 7 24 8 23 13 18 15 16 12 19 6 25 9 22 0 31 38 42 34 36 39 28 38 39 27 35 40 31 33 39 27 30 31 28 40 42 28 31 35 29 36 41 35 37 42 33 37 40 27 33 42 32 33 35 28 37 41 34 38 40 28 29 34 33 38 41
0 45 3 1 27 97 20 20 24 1 4367 5 19 3 21 2 22 1 23 4 20 10 14 6 18 7 17 9 15 0 0 8 16 11 13 1 23 0 4 20 7 17 10 14 12 12 5 19 2 22 1 23 8 16 9 15 30 31 43 31 40 44 27 34 38 32 39 44 31 35 38 32 36 38 29 33 39 32 41 43 28 29 36 33 37 41 36 37 40 29 34 42 27 35 40 31 39 41 34 36 44 28 42 43 37 42 44 28 32 37 29 38 40 27 29 32
0 46 3 1 27 100 22 21 25 1 4367 10 15 7 18 12 13 9 16 5 20 6 19 8 17 1 24 11 14 2 23 4 21 3 22 10 15 0 6 19 1 24 4 21 11 14 7 18 12 13 2 23 10 15 5 20 0 37 40 42 31 42 44 35 37 44 30 32 39 27 31 37 36 40 44 28 33 36 30 42 43 28 32 38 29 37 39 35 39 43 31 34 40 27 33 35 27 30 40 28 34 41 32 40 43 33 38 39 27 34 38 27 32 44 38 40 41 29 34 42
0 47 3 1 27 103 24 24 17 1 4367 6 11 2 15 7 10 3 14 4 13 1 16 5 12 8 9 8 9 6 11 3 14 1 16 5 12 0 7 10 4 13 5 12 3 14 6 11 2 15 1 16 8 9 1 16 6 11 35 44 46 32 37 44 27 39 44 36 41 46 42 44 45 37 39 42 27 29 33 31 38 44 28 29 43 30 36 40 27 31 37 34 40 43 28 35 45 38 40 45 28 34 38 28 31 46 40 42 46 32 36 45 38 41 43 30 31 41 27 32 43 33 37 46 31 34 45 27 41 45
0 48 3 1 27 106 26 26 35 1 4367 4 31 15 20 5 30 10 25 7 28 8 27 1 34 6 29 14 21 17 18 3 32 2 33 9 26 0 2 33 6 29 8 27 7 28 11 24 13 22 17 18 15 20 14 21 12 23 0 27 43 46 27 31 44 30 41 43 32 34 42 36 42 44 32 39 43 30 31 36 35 39 42 32 40 45 29 33 37 34 35 40 32 38 41 40 42 43 36 38 43 28 29 32 31 33 46 27 34 41 27 35 37 36 40 41 30 32 37 41 44 45 28 34 38 28 37 43 32 44 46 30 35 44 33 36 39
0 49 3 1 27 109 29 29 27 1 4367 11 16 7 20 13 14 3 24 9 18 4 23 12 15 10 17 5 22 1 26 6 21 8 19 2 25 0 1 26 5 22 10 17 4 23 3 24 6 21 2 25 13 14 9 18 11 16 12 15 34 43 48 31 42 46 37 40 46 29 36 38 32 37 42 34 35 42 32 33 46 28 31 39 27 30 31 41 43 45 29 32 39 29 40 43 28 40 47 31 35 48 27 36 39 29 41 46 38 46 48 28 38 45 28 30 46 33 41 47 31 38 43 30 36 41 37 39 43 33 38 39 30 32 38 27 29 44 28 32 35 27 42 48 31 45 47
0 50 3 1 27 112 32 29 37 1 4367 16 21 14 23 12 25 11 26 5 32 3 34 2 35 1 36 8 29 18 19 4 33 15 22 7 30 0 5 32 13 24 10 27 9 28 3 34 14 23 7 30 17 20 11 26 12 25 2 35 0 28 36 39 27 29 35 36 45 48 34 41 45 31 34 48 28 40 43 28 42 45 30 34 37 35 39 41 31 43 47 29 42 43 31 42 46 32 44 46 40 42 47 34 36 42 32 36 47 27 31 37 28 30 33 30 45 47 30 41 44 37 40 45 27 39 45 27 34 44 37 44 47 33 35 42 33 38 44 32 37 43 28 44 48 30 46 48
0 51 3 1 27 115 34 11 23 1 4367 6 17 1 22 2 21 11 12 4 19 3 20 5 18 8 15 7 16 9 14 10 13 6 17 2 21 0 11 12 6 17 1 22 7 16 3 20 4 19 8 15 9 14 5 18 2 21 10 13 11 12 28 34 41 27 38 44 31 33 49 29 46 47 34 35 48 37 40 45 27 30 49 29 36 37 32 42 50 38 40 48 34 42 45
0 52 3 1 27 118 37 37 29 1 4367 11 18 7 22 12 17 6 23 5 24 8 21 10 19 13 16 3 26 4 25 2 27 1 28 9 20 0 6 23 13 16 2 27 5 24 1 28 4 25 10 19 7 22 8 21 3 26 12 17 11 18 0 27 29 48 27 41 50 39 41 46 27 47 49 29 37 46 27 40 46 40 48 50 36 44 50 43 45 49 35 40 41 38 39 43 33 39 47 38 48 49 32 38 50 28 34 48 28 36 38 28 29 32 27 37 43 37 44 45 31 33 37 29 35 50 29 33 43 32 34 46 35 42 45 27 33 42 28 42 47 34 39 45 32 35 39 31 34 36 33 44 46 34 40 44 35 38 47 29 44 47 30 45 48 40 45 47 43 46 50 36 42 48
0 53 3 1 27 121 40 40 30 1 4367 7 23 13 17 14 16 15 15 12 18 6 24 8 22 11 19 2 28 10 20 5 25 4 26 9 21 0 9 21 14 16 10 20 3 27 13 17 2 28 1 29 12 18 7 23 4 26 6 24 5 25 8 22 35 46 52 29 36 40 31 48 50 33 35 45 28 44 46 27 36 47 27 34 44 38 39 46 33 38 51 36 48 49 31 34 37 41 44 50 29 34 45 28 32 33 27 29 52 41 46 48 34 35 49 30 31 35 37 39 47 28 42 45 42 43 49 28 38 40 30 41 49 32 34 41 42 44 51 28 47 52 29 42 46 45 47 50 32 44 45 34 38 42 40 49 51 36 37 41 29 35 37 30 40 44 30 47 51 28 34 36 29 41 43 29 38 50 31 44 49 29 39 48
0 54 3 1 27 124 43 11 31 1 4367 1 30 6 25 3 28 12 19 15 16 9 22 7 24 2 29 5 26 14 17 10 21 8 23 13 18 0 8 23 3 28 13 18 11 20 12 19 4 27 10 21 1 30 2 29 9 22 14 17 7 24 6 25 0 28 44 52 28 32 43 37 46 50 27 36 41 29 36 48 33 43 51 41 45 50 31 35 43 30 32 39 34 46 48 27 33 44
0 55 3 1 27 127 46 46 21 1 4367 3 18 4 17 10 11 5 16 9 12 2 19 8 13 6 15 1 20 7 14 5 16 9 12 6 15 0 9 12 5 16 7 14 2 19 8 13 10 11 6 15 1 20 4 17 3 18 8 13 1 20 3 18 7 14 27 35 38 32 44 52 27 36 48 32 33 38 35 47 49 28 31 50 39 49 52 28 32 46 33 49 51 47 50 51 28 39 47 32 34 40 29 39 45 27 44 49 30 32 53 36 52 53 34 37 39 31 37 46 29 34 36 32 35 48 30 40 47 35 41 43 28 45 51 29 33 50 38 43 51 44 45 54 30 34 50 29 38 42 39 48 50 42 45 53 28 37 41 42 50 52 30 49 54 35 46 50 46 48 51 47 52 54 33 36 43 27 34 54 27 41 46 34 42 48 30 39 43 37 42 49 29 44 53 32 41 45 31 36 42 27 33 52
0 56 3 1 27 130 49 49 32 1 4367 10 22 16 16 5 27 13 19 15 17 14 18 2 30 1 31 4 28 12 20 6 26 9 23 8 24 0 12 20 5 27 16 16 1 31 8 24 3 29 4 28 2 30 15 17 7 25 11 21 6 26 9 23 10 22 0 29 34 37 33 35 51 39 45 53 28 30 47 28 34 43 29 44 48 31 33 52 27 35 37 39 46 48 28 39 52 27 29 33 35 45 47 46 49 52 37 47 50 28 38 51 38 52 53 31 36 45 28 40 48 32 41 53 38 42 49 32 37 52 46 47 51 39 41 51 33 42 54 34 36 49 27 48 50 36 37 42 33 45 48 42 43 46 32 48 49 27 31 51 30 33 50 32 34 50 37 46 53 28 37 49 31 43 49 40 46 54 37 40 44 41 44 46 31 38 39 29 35 46 40 43 50 35 38 44 34 48 52 30 32 43 37 45 54 30 34 44 36 48 53 36 44 54
0 57 3 1 27 133 53 53 22 1 4367 3 19 2 20 4 18 11 11 1 21 9 13 8 14 7 15 5 17 10 12 6 16 1 21 4 18 0 5 17 1 21 9 13 10 12 6 16 7 15 3 19 2 20 8 14 0 0 4 18 10 12 9 13 4 18 1 21 33 51 53 35 45 48 37 44 52 28 37 39 39 44 56 34 49 55 41 46 47 50 51 54 32 41 52 38 48 54 27 45 54 28 38 55 40 45 55 46 54 56 42 49 52 28 43 50 27 32 33 28 35 42 27 31 48 31 34 44 35 38 50 40 49 54 32 37 42 29 31 40 45 52 53 34 36 52 27 40 50 40 41 44 28 46 49 28 34 51 36 41 51 33 36 48 30 32 39 31 37 56 39 47 50 30 31 43 34 50 53 29 39 46 28 44 54 33 50 56 47 52 54 38 41 45 29 43 49 27 29 52 36 43 53 31 33 52 42 44 48 33 35 44 30 37 54 48 49 56 28 32 53 27 47 49 36 54 55
0 54 3 2 27 81 43 43 27 0 4367 12 15 7 20 11 16 4 23 13 14 8 19 3 24 2 25 1 26 10 17 5 22 6 21 9 18 0 2 25 6 21 4 23 11 16 3 24 7 20 13 14 5 22 1 26 10 17 9 18 12 15 8 19 0 34 44 50 31 43 52 37 47 51 38 42 44 46 47 52 31 39 42 30 37 50 27 41 52 31 38 46 30 31 40 27 29 50 34 42 45 33 35 45 30 39 52 41 43 50 29 34 35 40 46 51 38 40 49 28 44 46 30 34 36 37 43 49 27 39 48 36 37 46 31 35 49 32 40 52 35 38 52 31 36 45 36 44 51 39 43 47 41 45 48 28 48 51 27 38 45 37 40 45 40 42 47 34 48 52 30 35 41 29 41 47 27 32 51 27 35 43 28 34 38 32 37 42 28 33 39 29 36 52 12 21 22 0 2 20 12 16 19 7 15 18 7 14 21 1 10 24 6 8 25 4 10 20 0 6 19 12 17 25 4 14 25 3 17 24 19 21 25 0 10 25 13 19 22 9 10 15 18 20 22 2 15 19 4 16 21 3 8 18 8 13 21 11 13 20 5 19 23 5 9 11 5 17 22 7 20 25 8 11 19 4 13 18 7 16 23 1 3 15 2 4 11 8 10 12 1 6 11 9 14 22 2 5 10 2 9 13 11 17 23 3 7 9 0 13 14 0 18 24 0 4 12 4 6 9 3 5 6
1 8 3 0 0 3 0 0 1 1 4367 0 0 0 0 0 0 0 0
1 10 3 0 0 5 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0
1 12 3 0 0 8 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0 0
1 14 3 0 0 11 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 16 3 0 0 14 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 18 3 0 0 18 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 20 3 0 0 22 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 22 3 0 0 27 0 0 27 1 4367 6 21 13 14 11 16 8 19 3 24 9 18 10 17 1 26 7 20 4 23 5 22
1 24 3 0 0 32 0 0 32 1 4367 12 20 5 27 16 16 8 24 13 19 15 17 14 18 3 29 1 31 10 22 2 30 11 21
1 26 3 0 0 38 0 0 19 1 4367 4 15 8 11 3 16 5 14 7 12 9 10 2 17 6 13 1 18 3 16 4 15 7 12 8 11
1 28 3 0 0 44 0 0 22 1 4367 9 13 11 11 5 17 10 12 4 18 1 21 6 16 8 14 2 20 7 15 3 19 5 17 10 12 6 16
1 30 3 0 0 51 0 0 25 1 4367 11 14 6 19 3 22 4 21 2 23 12 13 1 24 9 16 8 17 7 18 5 20 10 15 3 22 6 19 7 18
1 32 3 0 0 57 0 0 19 1 4367 5 14 4 15 2 17 1 18 6 13 3 16 7 12 9 10 8 11 4 15 9 10 7 12 1 18 2 17 3 16 8 11
1 34 3 0 0 65 0 0 32 1 4367 16 16 13 19 8 24 7 25 6 26 12 20 11 21 15 17 10 22 5 27 1 31 9 23 2 30 14 18 4 28 3 29 14 18
1 36 3 0 0 73 0 0 36 1 4367 6 30 3 33 16 20 12 24 0 0 7 29 13 23 17 19 10 26 14 22 5 31 9 27 11 25 2 34 4 32 1 35 8 28 15 21
1 38 3 0 0 81 0 0 40 1 4367 16 24 20 20 8 32 1 39 17 23 15 25 11 29 4 36 9 31 18 22 14 26 12 28 5 35 10 30 2 38 7 33 3 37 13 27 6 34
1 40 3 0 0 90 0 0 44 1 4367 1 43 7 37 11 33 8 36 5 39 0 0 12 32 17 27 4 40 14 30 2 42 16 28 10 34 19 25 6 38 20 24 3 41 21 23 18 26 15 29
1 42 3 0 0 99 0 0 49 1 4367 15 34 20 29 5 44 2 47 6 43 3 46 14 35 11 38 1 48 13 36 12 37 4 45 23 26 8 41 19 30 17 32 21 28 10 39 22 27 7 42 16 33
1 44 3 0 0 109 0 0 54 1 4367 6 48 20 34 1 53 18 36 9 45 7 47 24 30 17 37 12 42 4 50 3 51 19 35 22 32 23 31 16 38 8 46 25 29 15 39 26 28 10 44 5 49 27 27
1 46 3 0 0 119 0 0 59 1 4367 24 35 15 44 6 53 5 54 8 51 13 46 22 37 10 49 23 36 3 56 1 58 16 43 20 39 11 48 9 50 28 31 21 38 12 47 29 30 25 34 14 45 19 40 7 52
1 48 3 0 0 129 0 0 43 1 4367 4 39 20 23 12 31 10 33 16 27 8 35 5 38 11 32 18 25 15 28 1 42 2 41 14 29 19 24 21 22 9 34 6 37 3 40 13 30 17 26 7 36 7 36 5 38 2 41
1 50 3 0 0 140 0 0 35 1 4367 1 34 12 23 5 30 9 26 2 33 15 20 7 28 14 21 4 31 6 29 8 27 17 18 11 24 13 22 16 19 10 25 3 32 15 20 16 19 6 29 7 28 13 22 1 34 10 25 14 21
1 52 3 0 0 152 0 0 50 1 4367 25 25 22 28 21 29 19 31 5 45 9 41 12 38 6 44 14 36 18 32 20 30 16 34 2 48 11 39 17 33 13 37 1 49 10 40 24 26 23 27 7 43 3 47 15 35 4 46 8 42 18 32
1 54 3 0 0 163 0 0 54 1 4367 3 51 11 43 12 42 26 28 2 52 20 34 14 40 19 35 17 37 1 53 9 45 24 30 4 50 7 47 5 49 10 44 13 41 8 46 16 38 18 36 25 29 22 32 23 31 21 33 27 27 15 39 6 48
1 56 3 0 0 176 0 0 58 1 4367 4 54 7 51 8 50 22 36 11 47 10 48 17 41 0 0 21 37 12 46 3 55 19 39 2 56 23 35 25 33 16 42 26 32 9 49 1 57 14 44 15 43 13 45 28 30 5 53 20 38 6 52 24 34 18 40
1 58 3 0 0 188 0 0 47 1 4367 14 33 3 44 17 30 1 46 2 45 4 43 18 29 7 40 13 34 16 31 10 37 21 26 23 24 15 32 22 25 8 39 19 28 11 36 12 35 20 27 5 42 6 41 9 38 1 46 3 44 16 31 10 37 13 34 6 41
1 60 3 0 0 202 0 0 67 1 4367 27 40 19 48 9 58 15 52 3 64 8 59 24 43 23 44 28 39 20 47 30 37 11 56 6 61 26 41 25 42 4 63 32 35 18 49 13 54 22 45 1 66 10 57 5 62 2 65 31 36 29 38 16 51 33 34 14 53 17 50
1 62 3 0 0 215 0 0 71 1 4367 32 39 10 61 14 57 2 69 19 52 4 67 23 48 30 41 1 70 15 56 27 44 21 50 9 62 16 55 33 38 31 40 34 37 13 58 35 36 11 60 17 54 8 63 26 45 6 65 7 64 12 59 18 53 24 47 3 68 29 42 20 51
1 64 3 0 0 229 0 0 76 1 4367 25 51 23 53 5 71 18 58 27 49 32 44 12 64 20 56 28 48 38 38 11 65 9 67 30 46 37 39 29 47 17 59 13 63 10 66 36 40 21 55 16 60 19 57 4 72 14 62 7 69 1 75 15 61 24 52 8 68 31 45 34 42 6 70
1 66 3 0 0 244 0 0 61 1 4367 23 38 15 46 12 49 27 34 6 55 13 48 18 43 17 44 22 39 2 59 3 58 10 51 8 53 16 45 25 36 20 41 14 47 28 33 26 35 1 60 24 37 7 54 19 42 21 40 30 31 9 52 4 57 11 50 29 32 5 56 1 60 10 51 11 50
1 68 3 0 0 259 0 0 43 1 4367 14 29 5 38 2 41 6 37 18 25 10 33 17 26 13 30 1 42 3 40 16 27 21 22 20 23 12 31 7 36 15 28 11 32 9 34 8 35 4 39 19 24 20 23 2 41 8 35 1 42 19 24 17 26 3 40 16 27 13 30 6 37 14 29 5 38 18 25
1 70 3 0 0 274 0 0 68 1 4367 7 61 11 57 17 51 16 52 32 36 26 42 9 59 10 58 22 46 15 53 29 39 1 67 4 64 30 38 18 50 8 60 6 62 14 54 24 44 23 45 27 41 5 63 33 35 25 43 20 48 3 65 19 49 34 34 12 56 13 55 28 40 31 37 2 66 21 47 33 35
1 62 3 1 54 212 3 2 53 1 4367 22 31 26 27 21 32 14 39 17 36 18 35 5 48 4 49 13 40 25 28 8 45 19 34 10 43 24 29 3 50 1 52 6 47 20 33 9 44 12 41 15 38 2 51 11 42 7 46 16 37 23 30 4 49 1 52 6 47 26 27 19 34 55 57 58 54 56 61
1 64 3 1 54 224 5 4 56 1 4367 27 29 18 38 20 36 17 39 26 30 24 32 10 46 2 54 25 31 3 53 9 47 21 35 15 41 19 37 7 49 4 52 5 51 12 44 1 55 22 34 13 43 14 42 8 48 28 28 6 50 16 40 11 45 17 39 25 31 10 46 5 51 14 42 54 56 61 58 61 63 57 61 62 55 56 59
1 66 3 1 54 236 8 7 59 1 4367 25 34 29 30 20 39 12 47 1 58 9 50 5 54 10 49 6 53 4 55 22 37 17 42 23 36 27 32 3 56 2 57 24 35 13 46 18 41 11 48 19 40 7 52 14 45 26 33 15 44 21 38 28 31 26 33 16 43 11 48 3 56 8 51 9 50 54 57 63 55 58 61 56 61 64 60 63 64 57 59 64 56 59 63 59 61 65
1 68 3 1 54 248 11 8 62 1 4367 13 49 23 39 8 54 27 35 7 55 25 37 4 58 31 31 20 42 11 51 9 53 15 47 17 45 19 43 26 36 12 50 16 46 22 40 3 59 2 60 21 41 18 44 5 57 29 33 1 61 6 56 28 34 20 42 18 44 15 47 3 59 16 46 25 37 5 57 58 60 67 54 56 61 61 64 66 54 57 65 62 64 67 54 58 66 57 61 67 56 62 65
1 70 3 1 54 260 14 13 52 1 4367 15 37 12 40 9 43 22 30 0 0 18 34 23 29 11 41 24 28 14 38 16 36 6 46 20 32 17 35 3 49 1 51 19 33 4 48 7 45 10 42 13 39 8 44 21 31 25 27 2 50 5 47 10 42 5 47 11 41 18 34 15 37 26 26 12 40 23 29 8 44 54 63 66 56 61 64 55 64 66 55 56 60 55 57 69 58 67 69 59 65 66 62 67 68 54 65 69 56 62 66 60 64 68 58 61 66 58 60 65
1 72 3 1 54 272 18 18 54 1 4367 26 28 13 41 5 49 19 35 12 42 22 32 23 31 6 48 20 34 2 52 11 43 7 47 18 36 16 38 0 0 21 33 3 51 17 37 8 46 15 39 9 45 25 29 14 40 24 30 4 50 1 53 10 44 4 50 25 29 20 34 1 53 12 42 6 48 8 46 22 32 9 45 57 60 70 54 56 71 58 66 68 54 57 62 62 65 69 65 66 70 56 63 69 55 57 69 59 60 64 55 59 63 57 58 67 57 59 61 64 66 71 55 64 67 60 62 66 55 56 66 54 63 66 64 69 70
1 74 3 1 54 284 22 22 47 1 4367 8 39 6 41 19 28 11 36 7 40 17 30 23 24 16 31 12 35 3 44 2 45 10 37 14 33 5 42 15 32 1 46 22 25 18 29 9 38 20 27 21 26 13 34 4 43 20 27 16 31 22 25 2 45 19 28 18 29 12 35 6 41 5 42 14 33 20 27 15 32 7 40 3 44 61 67 68 60 62 69 58 66 73 55 60 67 54 63 68 54 57 60 58 64 68 61 64 71 62 64 70 55 58 70 57 64 67 63 65 69 55 59 64 60 71 72 56 68 72 54 59 72 55 56 71 56 60 70 62 65 73 56 58 61 59 66 71 57 59 68
1 76 3 1 54 296 27 27 49 1 4367 19 30 14 35 23 26 11 38 1 48 17 32 13 36 20 29 15 34 21 28 9 40 10 39 4 45 5 44 7 42 6 43 24 25 3 46 2 47 16 33 8 41 22 27 18 31 12 37 12 37 19 30 14 35 11 38 24 25 18 31 21 28 6 43 4 45 13 36 23 26 10 39 9 40 22 27 54 68 73 65 69 74 59 61 75 57 58 70 59 68 71 56 66 68 57 65 68 54 58 61 56 67 73 54 56 75 65 71 72 62 66 72 65 70 73 54 62 69 58 68 72 56 63 71 61 65 66 57 59 69 62 67 68 54 59 66 58 73 74 60 64 68 63 65 75 55 73 75 55 60 71 58 66 69 64 72 74
1 78 3 1 54 308 32 32 51 1 4367 13 38 10 41 8 43 14 37 2 49 22 29 20 31 17 34 1 50 24 27 3 48 15 36 9 42 12 39 5 46 21 30 25 26 6 45 19 32 11 40 16 35 7 44 4 47 18 33 23 28 14 37 1 50 6 45 23 28 7 44 11 40 15 36 13 38 16 35 24 27 21 30 2 49 17 34 10 41 55 57 70 58 70 76 56 58 74 59 71 74 54 71 76 59 66 77 60 72 74 55 63 76 60 65 75 56 66 68 57 66 75 59 65 76 55 73 75 54 56 67 57 58 67 64 75 77 70 73 74 66 74 76 55 62 77 57 61 76 63 67 77 63 64 73 54 68 75 56 71 72 54 57 64 56 60 64 57 62 65 61 63 70 58 72 75 62 69 75 62 64 72 57 69 71
1 80 3 1 54 320 38 38 53 1 4367 12 41 10 43 1 52 18 35 20 33 13 40 2 51 24 29 4 49 5 48 19 34 25 28 22 31 16 37 14 39 8 45 15 38 3 50 17 36 6 47 23 30 21 32 11 42 9 44 26 27 7 46 9 44 23 30 21 32 5 48 7 46 11 42 1 52 19 34 13 40 17 36 8 45 22 31 10 43 14 39 63 69 73 58 62 64 64 66 69 55 61 77 60 75 79 56 59 68 56 61 76 55 63 75 65 73 79 67 68 77 59 76 78 67 70 79 62 73 77 55 59 66 58 68 70 56 67 78 60 70 72 55 64 72 57 63 67 56 66 70 65 70 77 54 62 69 57 58 60 62 74 79 55 69 78 60 73 74 59 61 67 55 62 68 64 68 79 54 61 75 57 61 62 60 65 76 56 62 72 60 63 77 54 72 76 65 66 71 57 59 70 65 68 74
1 82 3 1 54 332 44 44 55 1 4367 14 41 12 43 24 31 11 44 5 50 18 37 8 47 7 48 6 49 4 51 10 45 22 33 19 36 15 40 27 28 21 34 25 30 2 53 1 54 16 39 26 29 17 38 9 46 23 32 13 42 20 35 3 52 25 30 4 51 17 38 24 31 2 53 8 47 7 48 16 39 22 33 26 29 15 40 20 35 10 45 11 44 67 70 81 55 72 78 63 68 77 61 65 80 54 65 68 67 72 80 66 76 80 60 69 73 58 66 74 56 59 74 55 61 64 58 62 78 59 67 76 54 73 74 55 66 69 57 59 80 63 67 79 56 62 80 57 67 75 62 64 76 56 78 81 61 72 74 58 64 71 64 75 81 54 59 71 56 63 71 55 71 75 55 67 73 66 70 79 56 58 60 54 56 79 64 69 80 59 70 75 69 70 76 57 61 70 58 68 75 69 71 81 61 73 77 65 67 78 74 77 80 54 62 75 62 67 77 58 61 79 54 70 78
1 84 3 1 54 344 51 51 57 1 4367 3 54 8 49 12 45 2 55 17 40 27 30 7 50 21 36 16 41 18 39 19 38 20 37 22 35 25 32 15 42 9 48 28 29 10 47 24 33 4 53 6 51 14 43 13 44 5 52 1 56 23 34 11 46 12 45 6 51 15 42 13 44 8 49 3 54 28 29 9 48 17 40 2 55 21 36 26 31 7 50 11 46 27 30 63 79 80 54 56 60 54 64 75 59 71 81 66 71 75 54 69 80 62 71 77 67 69 81 60 71 80 54 66 72 61 70 78 60 63 81 65 73 77 58 68 83 64 69 76 55 75 78 58 75 80 63 75 77 73 78 82 58 60 69 56 58 82 55 58 77 55 57 63 70 75 76 71 74 83 54 71 76 68 76 81 54 63 73 67 76 79 56 69 74 63 65 71 68 77 78 55 59 70 56 61 75 65 76 82 66 73 81 60 65 83 58 62 67 59 69 78 57 67 75 61 76 83 56 64 71 61 74 79 62 66 69 71 72 82 62 72 75 58 72 81 57 60 72 67 74 82 56 62 65 62 79 81
1 86 3 1 54 356 57 57 59 1 4367 11 48 8 51 6 53 22 37 1 58 19 40 26 33 7 52 12 47 27 32 15 44 28 31 16 43 20 39 23 36 17 42 9 50 25 34 10 49 5 54 4 55 21 38 13 46 2 57 14 45 29 30 24 35 6 53 1 58 14 45 12 47 21 38 18 41 13 46 26 33 2 57 8 51 27 32 22 37 29 30 11 48 20 39 3 56 55 69 82 74 77 81 55 73 75 56 60 77 61 66 69 66 71 81 64 66 73 63 67 68 64 68 84 58 60 75 70 75 84 66 70 78 54 60 79 56 59 85 55 57 81 54 67 85 67 81 83 71 73 77 54 58 61 59 64 83 71 82 84 55 62 84 69 77 83 74 78 83 59 73 76 68 73 78 76 79 85 65 73 82 66 80 82 55 72 83 62 65 72 59 63 75 62 82 85 61 73 79 60 64 69 58 66 74 61 64 80 57 83 85 60 68 85 59 65 68 59 69 70 56 75 79 58 71 80 59 60 81 68 77 82 56 63 65 63 64 81 57 65 67 59 79 80 65 83 84 55 77 85 68 71 79 58 65 78 67 77 79 61 74 76 63 78 85 72 76 84
1 88 3 1 54 368 65 4 61 1 4367 28 33 27 34 8 53 22 39 2 59 18 43 6 55 17 44 16 45 11 50 14 47 26 35 15 46 23 38 9 52 10 51 7 54 12 49 19 42 13 48 29 32 1 60 21 40 30 31 4 57 24 37 20 41 21 40 24 37 13 48 6 55 28 33 25 36 22 39 10 51 7 54 16 45 27 34 19 42 20 41 3 58 18 43 11 50 29 32 54 61 84 58 70 82 55 71 74 59 71 87
1 90 3 1 54 380 73 73 54 1 4367 8 46 21 33 13 41 1 53 22 32 2 52 20 34 4 50 9 45 6 48 14 40 11 43 23 31 27 27 10 44 24 30 25 29 16 38 15 39 12 42 18 36 26 28 19 35 17 37 5 49 7 47 3 51 5 49 1 53 22 32 25 29 10 44 20 34 3 51 7 47 6 48 26 28 19 35 8 46 4 50 21 33 15 39 17 37 24 30 11 43 64 73 82 77 84 89 67 76 87 64 78 88 72 79 83 54 69 71 59 69 86 58 68 81 55 65 75 56 71 85 66 80 83 69 78 80 54 78 84 54 59 67 74 78 86 54 57 81 60 64 77 62 73 78 55 61 76 68 79 80 61 78 89 58 61 70 59 68 89 59 84 87 71 87 89 72 81 88 68 73 88 60 66 73 61 67 69 82 87 88 59 64 66 76 78 83 58 65 83 66 71 75 68 77 86 61 65 77 54 63 88 58 63 69 56 58 75 69 76 85 71 76 88 75 77 87 54 65 76 80 82 84 79 85 88 66 69 89 71 77 81 67 83 84 54 72 85 60 63 74 71 74 83 81 83 89 65 74 87 59 80 88 56 64 76 57 68 82 56 59 83 55 64 71 57 83 87 71 82 86 54 58 86 64 72 75 66 85 86 69 77 88 57 73 75 60 72 80 54 61 73 73 76 79 65 73 84 56 63 77 68 70 85 57 58 85 57 79 84
1 92 3 1 54 392 81 22 56 1 4367 7 49 2 54 15 41 14 42 25 31 12 44 24 32 1 55 16 40 4 52 17 39 3 53 21 35 26 30 19 37 18 38 28 28 20 36 10 46 23 33 11 45 6 50 5 51 27 29 9 47 8 48 13 43 15 41 24 32 8 48 0 0 2 54 11 45 10 46 17 39 9 47 26 30 12 44 4 52 1 55 6 50 20 36 23 33 3 53 5 51 14 42 60 71 85 69 79 82 62 72 87 82 86 90 59 75 88 66 71 80 56 85 87 79 89 91 54 60 66 71 72 91 70 73 82 62 74 91 57 84 88 55 70 79 58 62 80 61 66 74 55 66 72 61 68 78 55 56 60 60 69 90 74 84 87 57 79 80
1 94 3 1 54 404 90 20 67 1 4367 4 63 27 40 22 45 9 58 6 61 12 55 3 64 21 46 16 51 13 54 23 44 28 39 11 56 20 47 30 37 31 36 17 50 5 62 1 66 33 34 10 57 14 53 32 35 29 38 7 60 2 65 19 48 29 38 14 53 8 59 27 40 15 52 9 58 3 64 7 60 5 62 19 48 18 49 26 41 25 42 20 47 10 57 33 34 32 35 16 51 4 63 13 54 62 65 74 57 76 90 66 87 91 55 63 90 65 69 72 68 74 80 56 72 80 58 71 92 69 70 74 86 88 93 59 78 84 59 69 93 58 78 81 76 81 85 56 71 75 54 70 92 73 76 80 70 79 93 60 62 67 59 60 76
1 96 3 1 54 416 99 29 69 1 4367 23 46 17 52 5 64 1 68 4 65 14 55 8 61 33 36 20 49 10 59 2 67 30 39 9 60 34 35 28 41 3 66 27 42 7 62 32 37 25 44 22 47 24 45 19 50 18 51 29 40 21 48 15 54 21 48 10 59 33 36 19 50 31 38 18 51 4 65 14 55 25 44 28 41 12 57 7 62 2 67 32 37 11 58 20 49 27 42 16 53 26 43 34 35 6 63 57 76 82 77 85 95 70 86 94 59 77 92 63 71 80 58 88 90 63 91 95 81 86 92 61 93 94 59 85 93 70 75 85 69 74 86 57 67 81 69 85 88 62 67 70 64 73 83 62 75 77 78 82 90 73 80 82 72 79 81 60 64 81 68 81 89 69 80 90 56 66 93 73 74 94 65 66 81 65 77 91 73 75 89 70 72 92
1 98 3 1 54 428 109 45 61 1 4367 18 43 8 53 3 58 28 33 24 37 20 41 23 38 1 60 15 46 10 51 13 48 29 32 5 56 25 36 21 40 22 39 26 35 4 57 19 42 17 44 9 52 30 31 12 49 11 50 27 34 14 47 2 59 22 39 5 56 18 43 30 31 8 53 14 47 29 32 10 51 16 45 11 50 25 36 27 34 21 40 6 55 15 46 12 49 9 52 2 59 13 48 7 54 4 57 17 44 60 89 97 59 75 95 65 67 74 72 89 94 56 58 77 64 79 85 59 74 88 63 85 97 72 75 79 83 89 95 63 73 92 54 57 65 63 78 96 57 78 97 57 69 84 55 61 62 74 81 96 55 71 82 58 60 67 56 64 93 59 71 83 62 66 93 63 86 88 74 85 95 59 68 79 60 68 80 70 80 97 54 85 92 58 69 76 57 58 85 63 74 79 54 91 93 64 69 87 61 68 95 58 79 93 66 71 96 55 63 75 60 82 85 77 85 94 86 90 94 73 78 93 71 81 97 54 77 80 66 87 94 63 64 70
1 100 3 1 54 440 119 6 55 1 4367 10 45 13 42 20 35 22 33 23 32 14 41 1 54 9 46 8 47 2 53 11 44 5 50 3 52 17 38 24 31 25 30 21 34 19 36 12 43 15 40 18 37 16 39 26 29 4 51 27 28 7 48 6 49 4 51 27 28 2 53 1 54 15 40 20 35 5 50 26 29 18 37 25 30 24 31 17 38 8 47 11 44 7 48 14 41 12 43 16 39 6 49 22 33 23 32 10 45 13 42 69 72 82 64 89 97 58 70 96 55 61 73 55 59 89 57 58 75
1 102 3 1 54 452 129 129 50 1 4367 23 27 10 40 6 44 2 48 22 28 12 38 5 45 14 36 24 26 19 31 17 33 18 32 0 0 11 39 13 37 15 35 7 43 9 41 16 34 4 46 8 42 21 29 3 47 1 49 20 30 13 37 22 28 10 40 17 33 5 45 2 48 16 34 23 27 7 43 18 32 25 25 19 31 21 29 15 35 3 47 12 38 24 26 14 36 13 37 20 30 4 46 11 39 22 28 8 42 9 41 6 44 85 97 101 80 84 101 65 91 101 82 84 97 61 67 74 65 68 97 93 94 96 54 79 91 56 62 98 55 86 99 55 57 75 68 77 98 73 84 87 72 84 99 58 69 73 59 75 85 74 78 81 69 77 96 69 80 98 69 84 89 78 91 100 54 57 88 57 73 101 59 73 82 64 92 99 74 86 101 70 72 95 64 87 89 55 66 91 67 73 90 66 70 85 55 81 96 71 81 100 68 99 100 69 78 97 59 61 65 72 79 94 55 56 63 62 81 84 60 62 67 54 63 74 70 94 97 72 88 97 81 85 86 63 66 94 69 72 74 56 80 100 56 68 83 57 87 96 67 75 79 69 71 93 58 75 86 78 83 89 55 76 78 64 75 90 60 89 92 59 62 96 65 75 89 54 68 101 74 76 84 54 72 76 64 66 72 61 81 88 59 71 98 77 78 95 80 83 97 61 75 95 54 78 86 61 79 87 75 78 96 73 77 99 55 98 101 76 82 100 79 80 88 68 84 95 71 88 101 79 92 97 70 96 101 63 70 75 58 70 93 64 81 91 70 88 100 75 80 91 68 78 92 65 81 95 57 68 72 68 91 94 62 94 101 79 85 90 73 79 83 65 83 86 68 76 86 56 90 95 65 73 96 54 90 98 72 89 90 76 88 99 78 84 98 59 84 90 57 63 65 54 64 84 66 87 90 58 62 100 81 89 101 58 67 89 61 76 89 57 70 89 63 77 100 60 75 101 61 63 91 64 93 95 57 67 91 67 69 82 59 60 77 65 71 77 69 81 87 64 67 98 54 73 94 54 67 96 66 86 98 80 86 94 58 65 87 60 74 100 54 97 99 59 67 80 57 90 92 60 64 78 62 66 74 60 73 88
1 104 3 1 54 464 140 21 58 1 4367 4 54 27 31 14 44 16 42 0 0 21 37 1 57 2 56 3 55 11 47 5 53 23 35 26 32 17 41 25 33 8 50 9 49 28 30 24 34 19 39 18 40 7 51 6 52 20 38 12 46 22 36 15 43 1 57 15 43 8 50 10 48 13 45 27 31 19 39 28 30 26 32 18 40 23 35 7 51 11 47 20 38 9 49 3 55 22 36 21 37 16 42 2 56 4 54 14 44 24 34 25 33 6 52 76 79 92 75 92 101 74 89 92 72 75 82 71 92 99 84 96 102 65 66 78 55 64 75 56 84 95 79 91 93 57 58 71 64 68 84 68 74 82 59 64 71 69 77 80 55 76 86 59 74 101 57 88 92 55 94 103 59 83 103 74 90 102
1 106 3 1 54 476 152 152 59 1 4367 16 43 27 32 8 51 10 49 15 44 22 37 29 30 7 52 18 41 28 31 21 38 20 39 14 45 25 34 9 50 3 56 6 53 17 42 1 58 19 40 2 57 24 35 12 47 5 54 23 36 11 48 13 46 14 45 19 40 21 38 22 37 16 43 29 30 18 41 17 42 13 46 10 49 15 44 4 55 27 32 7 52 8 51 2 57 11 48 23 36 3 56 5 54 24 35 26 33 20 39 1 58 28 31 25 34 54 60 97 96 98 101 64 100 102 56 60 92 54 65 80 56 70 85 58 74 88 62 92 97 68 101 102 91 95 105 79 88 102 66 68 91 58 89 95 61 83 102 66 99 105 56 79 93 70 82 94 57 71 78 64 79 95 55 62 76 70 90 98 59 67 72 75 82 99 55 68 93 58 61 66 65 81 96 84 87 94 62 65 105 56 65 76 87 92 95 74 95 97 63 72 79 55 81 102 61 65 97 61 64 75 56 72 90 72 80 104 62 85 89 69 74 101 67 83 99 67 74 85 66 71 75 65 75 87 91 96 99 54 64 104 54 71 92 64 99 101 69 78 96 57 63 97 66 70 81 78 85 92 55 63 70 87 89 99 72 86 100 78 93 101 68 92 105 61 89 92 60 93 104 69 80 83 57 73 95 54 73 100 54 57 87 60 64 83 55 56 96 71 90 94 55 94 97 77 101 103 60 81 100 62 86 95 56 86 98 57 85 102 60 71 99 77 91 102 64 71 86 70 79 84 54 62 83 78 89 103 82 84 95 63 64 87 54 76 88 59 60 63 79 82 91 79 103 104 84 99 102 59 68 78 80 97 105 59 80 84 62 73 96 57 74 100 57 75 92 69 85 104 75 78 97 75 85 101 55 73 75 78 88 90 63 69 86 57 89 90 66 80 92 54 79 86 68 73 81 65 68 88 66 76 95 71 79 80 57 68 72 79 90 105 68 84 104 67 82 87 69 91 97 77 79 100 59 73 89 58 92 103 61 63 71 69 81 90 65 95 98 82 93 100 67 75 103 64 96 103 79 81 101 56 99 100 55 58 87 63 94 99 65 71 74 59 65 101 62 70 77 58 73 79 72 91 98 56 75 89 57 70 83 73 87 97 59 79 97 61 87 104 57 60 80 72 82 92 70 75 91 66 86 103 64 73 85 68 76 86 59 81 92 58 65 104 85 88 98 63 65 84 64 68 77 57 76 82 63 67 104 55 77 104 67 73 91 82 86 89 76 87 102 57 77 81 56 71 104 60 67 88 75 95 96
1 108 3 1 54 488 163 163 54 1 4367 13 41 21 33 8 46 5 49 22 32 23 31 26 28 15 39 25 29 9 45 17 37 20 34 1 53 11 43 3 51 16 38 14 40 2 52 24 30 6 48 4 50 18 36 7 47 10 44 19 35 12 42 0 0 21 33 10 44 15 39 4 50 7 47 14 40 24 30 1 53 3 51 19 35 16 38 22 32 11 43 12 42 18 36 9 45 5 49 26 28 25 29 0 0 17 37 13 41 6 48 20 34 8 46 23 31 2 52 76 96 106 89 101 102 61 87 91 58 61 104 54 57 98 82 97 105 64 80 89 72 74 102 60 80 82 70 74 95 63 97 107 81 91 100 66 81 105 57 80 93 76 83 105 73 78 102 58 72 93 83 91 99 80 90 102 84 96 98 70 90 93 55 72 95 79 83 85 60 63 85 63 76 87 57 74 94 64 66 103 55 71 107 64 69 99 55 63 96 68 73 103 59 87 100 68 92 98 88 93 98 68 81 82 57 60 103 78 83 93 56 67 72 82 86 95 55 65 82 61 76 79 66 73 93 58 84 88 72 82 104 58 80 103 62 77 90 56 77 86 78 99 105 68 79 105 61 67 102 54 92 99 80 91 96 68 74 87 68 104 106 55 86 99 55 56 106 60 69 91 82 88 101 63 84 92 91 93 94 75 79 86 57 100 102 67 80 92 72 81 89 66 78 89 68 90 94 54 58 87 79 81 96 54 59 101 79 87 106 63 77 89 59 79 95 60 98 105 67 86 98 77 96 107 87 90 98 67 93 101 66 70 76 58 73 82 69 78 87 63 86 104 70 72 107 95 96 105 60 78 88 56 94 101 85 86 101 62 68 100 93 100 104 65 100 107 85 95 102 65 90 106 63 70 91 62 73 96 65 69 70 66 72 100 58 65 77 62 93 103 79 84 93 59 65 89 77 78 104 64 67 104 62 71 82 54 73 86 64 71 84 54 61 65 70 75 78 77 82 85 73 81 94 69 73 76 56 75 90 54 63 93 66 74 92 65 68 101 71 92 96 55 79 90 57 81 104 79 89 98 65 75 85 72 75 80 57 61 96 71 86 97 72 92 97 85 90 104 66 83 104 75 99 103 73 95 98 58 68 97 55 77 83 62 84 101 71 90 99 58 83 102 54 83 96 81 83 86 59 60 90 72 105 106 57 79 82 74 93 96 75 101 104 57 64 106 75 95 107 59 72 77 55 62 105 56 62 99 69 82 106 74 97 101 69 81 95 55 64 70 56 76 104 58 69 90 55 60 100 54 75 106 57 65 76 57 87 105 68 70 89 89 100 106 63 65 74 60 67 106 59 61 81 57 68 77 71 93 105 59 68 96 72 76 101 68 71 80
1 110 3 1 54 500 176 176 62 1 4367 30 32 23 39 17 45 27 35 9 53 2 60 7 55 16 46 0 0 11 51 3 59 25 37 24 38 12 50 5 57 21 41 10 52 6 56 20 42 26 36 19 43 15 47 28 34 14 48 29 33 8 54 4 58 3 59 2 60 10 52 19 43 18 44 11 51 26 36 15 47 17 45 23 39 1 61 28 34 27 35 29 33 6 56 4 58 12 50 13 49 24 38 22 40 8 54 14 48 5 57 21 41 9 53 25 37 7 55 20 42 54 82 87 71 88 94 82 86 98 58 62 86 70 82 105 56 90 94 63 82 92 61 74 86 76 95 106 76 102 107 70 93 104 80 96 98 55 84 109 64 66 87 59 75 77 71 93 96 75 88 101 57 67 109 56 61 84 74 78 82 63 65 70 71 86 105 68 103 106 68 87 88 69 79 106 67 88 95 60 65 67 54 95 100 62 87 106 65 91 93 58 92 104 79 88 98 59 106 109 74 89 106 58 67 99 83 88 108 72 86 107 84 100 103 77 89 93 60 69 99 79 99 100 62 80 84 80 90 99 56 81 103 57 82 88 63 80 95 92 105 107 62 75 85 55 93 108 67 86 103 78 101 102 57 58 66 61 83 95 61 64 77 54 64 73 60 72 109 85 102 109 56 98 100 65 80 106 70 84 96 61 72 79 64 78 108 79 80 105 71 84 99 63 77 109 72 96 101 57 74 81 75 99 105 54 57 92 74 103 109 79 84 89 55 87 89 89 96 100 60 64 103 56 72 83 73 77 95 69 89 92 55 69 107 60 77 85 87 97 109 55 75 102 57 90 97 55 62 65 74 80 100 54 69 88 59 79 91 60 70 108 89 103 104 65 90 98 69 73 82 65 107 109 58 65 94 73 84 106 80 83 109 62 69 108 56 78 96 61 66 73 63 87 107 54 91 107 77 103 108 56 73 104 63 73 81 93 97 107 65 81 92 61 101 106 70 85 98 82 89 109 93 98 101 65 105 108 75 104 109 55 68 98 63 74 76 75 79 87 63 90 101 57 89 108 67 91 105 66 85 88 63 100 106 59 62 90 72 84 88 90 93 102 67 74 87 62 91 102 75 83 84 55 78 94 66 81 97 61 62 98 73 86 92 74 83 97 68 70 73 67 71 82 78 83 99 62 73 100 68 82 85 57 94 105 65 71 85 72 106 108 70 81 95 69 71 109 75 78 93 59 68 92 55 61 67 75 81 108 64 100 109 79 95 97 61 75 90 58 79 90 68 74 94 70 76 83 55 91 104 87 95 104 65 68 72 70 78 89 81 85 90 80 85 94 57 71 95 57 83 87 70 90 107 77 81 99 81 84 93 76 82 104 58 91 108 69 74 93 63 68 105 71 87 100 85 101 108 54 89 98 82 97 100 67 89 94 68 77 100 63 69 91 56 66 108 60 81 91 55 58 64 79 83 107 70 92 106
1 108 3 2 54 324 164 1 54 0 4367 0 0 9 45 22 32 1 53 18 36 19 35 11 43 8 46 17 37 10 44 7 47 5 49 13 41 21 33 4 50 2 52 24 30 23 31 12 42 14 40 20 34 6 48 3 51 25 29 16 38 15 39 26 28 17 37 19 35 22 32 1 53 23 31 10 44 15 39 16 38 4 50 9 45 12 42 6 48 25 29 26 28 18 36 8 46 0 0 21 33 14 40 7 47 20 34 3 51 13 41 24 30 2 52 5 49 11 43 73 98 101 7 35 38
0 58 3 1 27 136 56 56 27 1 4367 8 19 11 16 13 14 3 24 12 15 5 22 2 25 6 21 9 18 4 23 1 26 10 17 7 20 0 5 22 11 16 13 14 6 21 7 20 1 26 4 23 10 17 12 15 9 18 3 24 8 19 2 25 13 14 6 21 0 32 36 39 35 49 52 41 45 47 33 47 53 37 43 47 33 35 48 31 34 52 31 36 44 34 48 49 36 37 49 29 34 46 28 30 37 27 47 49 29 36 56 27 38 48 32 38 40 29 39 47 40 43 56 51 54 55 29 40 48 31 45 56 34 38 51 33 36 45 34 44 45 37 44 56 30 50 52 32 50 51 32 47 56 30 35 55 31 46 51 29 52 53 28 46 53 42 52 54 30 41 44 42 48 55 30 36 54 36 41 55 28 39 55 31 33 37 37 40 55 35 45 54 30 42 51 44 47 51 27 39 45 31 41 43 43 49 51 29 42 49 31 39 49 41 51 56 27 42 46 37 39 46 37 50 53 43 46 54 32 34 53 32 41 48 31 35 38
0 59 3 1 27 139 60 60 23 1 4367 5 18 7 16 2 21 11 12 6 17 4 19 9 14 10 13 1 22 3 20 8 15 7 16 8 15 0 6 17 10 13 1 22 5 18 9 14 11 12 2 21 7 16 4 19 8 15 3 20 4 19 7 16 1 22 5 18 2 21 28 50 58 34 45 49 30 31 50 54 56 58 33 48 52 34 47 57 35 44 45 38 49 58 36 45 57 37 42 47 39 41 52 30 46 57 34 46 53 33 36 55 27 41 49 36 47 52 39 43 57 27 38 54 27 33 50 46 47 54 33 42 45 37 50 55 30 41 55 37 40 58 31 44 48 51 56 57 39 48 50 38 40 44 38 41 47 28 32 36 28 34 40 43 47 49 35 39 51 34 35 43 46 50 51 29 35 54 42 43 50 32 34 39 42 44 53 32 44 56 27 29 42 41 46 58 49 51 54 38 43 55 30 36 43 27 48 51 36 37 53 48 53 57 35 49 55 34 52 55 40 52 54 28 38 48 32 46 48 33 43 51 35 47 58 31 42 58 28 33 37 39 42 55 44 49 52 29 33 46
0 60 3 1 27 142 64 64 35 1 4367 15 20 8 27 14 21 3 32 17 18 7 28 12 23 6 29 9 26 11 24 2 33 5 30 10 25 0 2 33 7 28 10 25 5 30 15 20 17 18 9 26 14 21 13 22 8 27 4 31 11 24 3 32 6 29 16 19 1 34 0 44 49 57 32 37 43 45 51 57 34 45 47 36 38 46 32 49 52 34 38 54 33 48 56 35 37 39 27 32 57 30 31 34 27 45 48 29 50 51 29 52 58 31 37 57 35 51 53 29 38 40 28 51 56 47 55 57 36 42 51 28 40 42 29 35 46 45 54 56 28 54 58 41 46 52 40 47 58 37 44 48 38 39 44 37 42 53 31 43 51 48 50 54 39 56 57 27 41 54 28 29 49 42 48 57 30 41 47 33 42 43 38 52 56 52 53 55 31 50 52 46 47 56 32 46 48 28 30 57 32 33 58 36 40 45 37 41 45 31 36 49 32 44 55 33 37 52 31 54 55 31 40 48 30 33 39 29 31 45 27 30 58 34 49 56 39 45 53 30 50 53 27 50 56 42 47 52 32 39 42 36 48 52 34 40 51 43 49 53 35 49 58
0 61 3 1 27 145 67 67 24 1 4367 1 23 9 15 11 13 2 22 8 16 6 18 3 21 12 12 7 17 5 19 4 20 10 14 10 14 0 6 18 9 15 11 13 0 0 4 20 5 19 3 21 1 23 8 16 2 22 10 14 7 17 0 0 7 17 9 15 1 23 8 16 51 57 59 28 36 51 38 44 51 32 43 56 30 40 52 46 47 54 31 33 44 33 40 58 32 40 47 30 32 49 32 45 55 52 53 58 39 43 49 48 57 60 28 43 55 52 54 60 29 45 59 41 49 52 35 38 42 38 48 58 34 39 42 29 36 58 34 44 47 43 47 51 45 49 57 28 33 59 27 38 47 54 58 59 35 48 52 47 53 60 28 42 46 51 55 58 35 37 47 41 56 58 32 42 52 31 40 56 30 33 45 29 31 38 35 40 41 27 32 34 33 36 37 40 49 60 33 50 51 36 45 48 46 55 60 31 34 36 28 38 53 32 35 46 39 50 54 39 41 55 27 29 51 34 37 59 29 34 49 52 55 57 44 53 59 28 34 57 42 48 51 45 53 56 43 45 50 34 40 51 28 29 41 27 37 50 50 55 59 32 36 53 27 30 58 30 54 56 44 48 49
1 112 3 1 54 512 188 188 51 1 4367 3 48 17 34 10 41 22 29 23 28 18 33 25 26 9 42 7 44 14 37 11 40 6 45 20 31 15 36 8 43 1 50 19 32 16 35 12 39 13 38 5 46 2 49 4 47 24 27 21 30 4 47 23 28 11 40 2 49 12 39 22 29 3 48 14 37 1 50 13 38 15 36 7 44 10 41 4 47 9 42 6 45 21 30 5 46 23 28 16 35 18 33 8 43 20 31 25 26 19 32 24 27 17 34 15 36 22 29 21 30 19 32 74 85 100 59 70 91 55 77 79 81 98 110 61 62 72 55 71 96 58 60 109 85 89 105 67 71 102 94 97 105 62 77 102 64 70 107 57 67 111 90 93 106 86 90 107 68 81 96 81 97 108 71 72 93 65 89 104 54 62 71 58 91 111 86 89 101 60 63 80 96 102 110 55 60 81 77 104 110 74 97 102 86 88 108 80 83 93 65 83 107 64 78 83 63 71 99 71 86 94 57 62 106 72 80 94 58 72 103 60 70 76 88 102 104 71 98 104 61 97 100 94 107 110 60 87 103 86 91 97 79 94 102 65 76 99 89 92 103 57 65 77 67 95 101 59 95 111 54 96 109 74 98 101 56 88 94 56 76 81 55 61 99 84 96 100 87 93 102 86 106 109 64 74 96 56 70 92 69 77 87 85 90 108 81 84 102 57 79 93 56 105 107 59 64 100 61 90 101 80 107 109 78 80 84 56 74 91 64 77 95 56 100 102 66 70 100 68 83 100 65 78 96 54 87 111 88 92 107 61 67 74 71 95 109 68 90 109 56 68 86 82 84 99 67 68 87 55 57 97 56 96 99 70 75 102 58 84 94 55 85 95 76 80 103 59 81 82 68 71 103 77 98 106 62 64 94 64 86 110 62 93 98 54 92 102 73 75 79 56 58 83 66 79 84 72 75 111 70 82 101 86 93 96 63 69 100 59 77 86 54 66 83 66 99 103 54 57 89 83 85 103 63 64 105 60 108 110 86 99 104 74 79 108 72 78 88 57 90 105 68 77 91 61 68 85 71 84 110 76 96 108 74 103 107 70 86 95 75 93 107 72 91 107 66 82 85 65 79 81 58 65 95 75 84 98 54 79 85 57 94 100 63 75 91 67 81 89 75 103 110 56 59 89 98 103 111 87 90 99 76 97 106 66 68 104 55 58 108 65 68 88 67 90 96 63 76 86 60 67 79 83 92 96 65 91 103 63 82 94 54 74 84 58 81 85 70 72 89 89 99 106 71 81 100 58 66 77 55 69 73 62 78 97 80 99 100 71 77 105 72 83 108 79 91 106 54 76 95 57 59 66 57 60 86 70 74 78 68 78 101 71 82 106 54 93 104 65 66 111 62 89 110 72 76 101 60 92 97 55 66 88 82 103 108 54 59 94 61 73 78 69 84 93 57 84 88 67 69 78 67 70 73 93 103 109 78 86 100 73 103 105 64 69 75 67 83 109 61 66 93 54 99 110 60 75 78 66 95 106 60 62 95 74 80 82 57 68 110 61 88 106 78 91 110
1 114 3 1 54 524 202 28 58 1 4367 14 44 5 53 26 32 2 56 0 0 20 38 25 33 8 50 1 57 15 43 22 36 19 39 10 48 3 55 18 40 28 30 24 34 13 45 7 51 6 52 12 46 16 42 27 31 9 49 11 47 17 41 21 37 27 31 15 43 23 35 26 32 14 44 5 53 24 34 20 38 21 37 11 47 6 52 28 30 9 49 7 51 16 42 17 41 22 36 8 50 4 54 1 57 29 29 19 39 3 55 2 56 25 33 12 46 13 45 10 48 18 40 20 38 84 105 111 60 68 103 63 99 110 73 89 111 86 89 90 54 56 100 72 82 85 68 87 90 74 84 90 71 90 111 57 67 91 74 91 113 80 86 91 74 89 92 57 89 102 59 72 98 56 60 62 54 71 91 83 89 98 62 81 109 66 68 109 56 104 109 63 66 88 103 107 110 55 57 72 60 66 112 87 106 111 69 71 80
0 11 4 0 0 17 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0
0 12 4 0 0 21 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0 0
0 13 4 0 0 26 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0 0 0
0 14 4 0 0 32 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 15 4 0 0 39 0 0 1 0 4367 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 16 4 0 0 46 0 0 15 1 4367 4 11 2 13 6 9 3 12 5 10 7 8 1 14 7 8
0 17 4 0 0 55 0 0 27 1 4367 8 19 11 16 3 24 2 25 12 15 4 23 9 18 13 14 0
0 18 4 0 0 65 0 0 16 1 4367 2 14 6 10 7 9 5 11 3 13 1 15 4 12 8 8 1 15
0 19 4 0 0 76 0 0 19 0 4367 9 10 7 12 4 15 1 18 2 17 6 13 3 16 5 14 8 11 0
0 20 4 0 0 88 0 0 11 1 4367 3 8 5 6 1 10 4 7 2 9 1 10 4 7 5 6 3 8 2 9
0 21 4 0 0 101 0 0 25 1 4367 9 16 7 18 2 23 4 21 11 14 3 22 8 17 1 24 6 19 5 20 0
0 22 4 0 0 116 0 0 23 1 4367 5 18 3 20 8 15 2 21 6 17 4 19 7 16 11 12 9 14 10 13 1 22
0 23 4 0 0 132 0 0 43 1 4367 5 38 20 23 12 31 16 27 9 34 6 37 13 30 4 39 3 40 15 28 10 33 0
0 24 4 0 0 149 0 0 21 1 4367 7 14 2 19 9 12 8 13 10 11 5 16 6 15 4 17 3 18 1 20 5 16 9 12
0 25 4 0 0 168 0 0 21 1 4367 4 17 1 20 6 15 7 14 2 19 10 11 8 13 5 16 3 18 9 12 4 17 8 13 0
0 26 4 0 0 189 0 0 27 1 4367 3 24 2 25 11 16 4 23 13 14 8 19 9 18 5 22 10 17 12 15 7 20 6 21 1 26
0 27 4 0 0 211 0 0 35 1 4367 16 19 14 21 4 31 5 30 13 22 7 28 15 20 9 26 17 18 8 27 11 24 1 34 10 25 0
0 28 4 0 0 235 0 0 26 1 4367 11 15 13 13 12 14 7 19 9 17 5 21 1 25 8 18 4 22 6 20 3 23 2 24 10 16 7 19
0 29 4 0 0 261 0 0 29 0 4367 3 26 10 19 6 23 5 24 1 28 12 17 4 25 13 16 11 18 7 22 9 20 8 21 14 15 2 27 0
0 30 4 0 0 288 0 0 41 1 4367 4 37 5 36 8 33 3 38 12 29 17 24 9 32 19 22 7 34 20 21 18 23 1 40 2 39 10 31 13 28
0 31 4 0 0 317 0 0 45 1 4367 1 44 15 30 6 39 17 28 10 35 7 38 8 37 11 34 16 29 5 40 2 43 9 36 19 26 22 23 3 42 0
0 32 4 0 0 349 0 0 29 1 4367 3 26 1 28 9 20 10 19 8 21 6 23 7 22 2 27 12 17 5 24 11 18 13 16 4 25 14 15 7 22 13 16
0 33 4 0 0 382 0 0 38 1 4367 19 19 12 26 14 24 16 22 7 31 6 32 9 29 15 23 2 36 3 35 18 20 5 33 13 25 4 34 11 27 1 37 0
0 34 4 0 0 417 0 0 32 1 4367 4 28 14 18 1 31 2 30 12 20 11 21 8 24 9 23 10 22 3 29 13 19 6 26 15 17 7 25 16 16 5 27 9 23
0 35 4 0 0 455 0 0 35 1 4367 2 33 9 26 15 20 11 24 4 31 17 18 1 34 14 21 3 32 12 23 16 19 10 25 7 28 5 30 8 27 13 22 6 29 0
0 36 4 0 0 495 0 0 38 0 4367 2 36 17 21 7 31 5 33 10 28 3 35 0 0 12 26 8 30 1 37 14 24 16 22 18 20 13 25 15 23 9 29 6 32 4 34
0 37 4 0 0 536 0 0 59 1 4367 3 56 26 33 1 58 25 34 9 50 24 35 2 57 18 41 11 48 10 49 15 44 20 39 14 45 22 37 6 53 12 47 19 40 5 54 0
0 38 4 0 0 581 0 0 48 1 4367 12 36 3 45 20 28 11 37 9 39 7 41 4 44 2 46 0 0 13 35 6 42 5 43 18 30 17 31 1 47 22 26 21 27 15 33 23 25
0 39 4 0 0 627 0 0 52 1 4367 24 28 21 31 4 48 19 33 22 30 1 51 6 46 15 37 8 44 5 47 10 42 11 41 25 27 7 45 20 32 9 43 14 38 2 50 3 49 0
0 40 4 0 0 676 0 0 45 1 4367 19 26 9 36 10 35 11 34 14 31 3 42 18 27 20 25 2 43 7 38 6 39 16 29 12 33 4 41 22 23 5 40 15 30 8 37 21 24 1 44
0 41 4 0 0 728 0 0 80 1 4367 9 71 36 44 15 65 2 78 27 53 4 76 10 70 19 61 16 64 7 73 20 60 13 67 38 42 11 69 31 49 12 68 1 79 3 77 32 48 28 52 0
0 42 4 0 0 782 0 0 39 1 4367 1 38 14 25 4 35 2 37 17 22 12 27 16 23 3 36 13 26 15 24 7 32 10 29 5 34 9 30 19 20 18 21 6 33 8 31 11 28 7 32 12 27
0 43 4 0 0 839 0 0 44 1 4367 10 34 6 38 3 41 17 27 20 24 5 39 14 30 21 23 7 37 13 31 4 40 16 28 22 22 8 36 18 26 2 42 12 32 15 29 19 25 9 35 1 43 0
0 44 4 0 0 899 0 0 56 1 4367 3 53 9 47 12 44 2 54 21 35 27 29 25 31 7 49 20 36 14 42 17 39 15 41 5 51 18 38 23 33 22 34 6 50 16 40 10 46 28 28 26 30 11 45
0 45 4 0 0 961 0 0 48 1 4367 3 45 13 35 1 47 11 37 12 36 2 46 9 39 24 24 16 32 6 42 15 33 18 30 19 29 20 28 7 41 5 43 4 44 21 27 23 25 8 40 22 26 17 31 0
0 46 4 0 0 1026 0 0 68 1 4367 21 47 7 61 23 45 30 38 22 46 25 43 12 56 33 35 11 57 8 60 6 62 17 51 32 36 15 53 14 54 4 64 31 37 26 42 18 50 16 52 9 59 29 39 1 67
0 47 4 0 0 1094 0 0 52 1 4367 23 29 5 47 24 28 10 42 16 36 4 48 2 50 11 41 20 32 12 40 18 34 25 27 6 46 3 49 0 0 1 51 9 43 8 44 21 31 7 45 22 30 14 38 17 35 0
0 48 4 0 0 1165 0 0 58 1 4367 28 30 18 40 24 34 22 36 27 31 19 39 1 57 14 44 26 32 3 55 16 42 11 47 8 50 6 52 12 46 21 37 10 48 0 0 20 38 5 53 4 54 15 43 7 51 9 49
1 10 4 0 0 8 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0
1 12 4 0 0 15 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0 0
1 14 4 0 0 26 0 0 1 0 4367 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 16 4 0 0 39 0 0 13 1 4367 3 10 6 7 1 12 2 11 5 8 4 9 4 9 2 11
1 18 4 0 0 57 0 0 19 0 4367 3 16 6 13 9 10 4 15 8 11 2 17 5 14 7 12 1 18
1 20 4 0 0 78 0 0 26 1 4367 12 14 9 17 6 20 10 16 1 25 3 23 8 18 2 24 7 19 4 22
1 22 4 0 0 105 0 0 35 1 4367 2 33 15 20 9 26 14 21 4 31 13 22 5 30 16 19 10 25 1 34 12 23
1 24 4 0 0 138 0 0 23 0 4367 4 19 5 18 9 14 3 20 10 13 2 21 11 12 8 15 7 16 1 22 6 17 4 19
1 26 4 0 0 176 0 0 25 1 4367 7 18 1 24 5 20 12 13 8 17 9 16 4 21 11 14 10 15 2 23 3 22 6 19 6 19
1 28 4 0 0 220 0 0 22 1 4367 8 14 6 16 5 17 10 12 2 20 4 18 9 13 0 0 3 19 1 21 7 15 10 12 6 16 9 13
1 30 4 0 0 272 0 0 45 1 4367 22 23 19 26 14 31 18 27 15 30 5 40 2 43 12 33 13 32 20 25 11 34 9 36 3 42 8 37 4 41
1 32 4 0 0 331 0 0 47 1 4367 18 29 13 34 20 27 10 37 4 43 5 42 8 39 22 25 17 30 16 31 7 40 23 24 14 33 6 41 9 38 15 32
1 34 4 0 0 398 0 0 44 1 4367 15 29 9 35 17 27 19 25 6 38 2 42 12 32 0 0 18 26 3 41 13 31 5 39 21 23 7 37 20 24 16 28 1 43
1 36 4 0 0 473 0 0 43 1 4367 2 41 19 24 21 22 14 29 10 33 12 31 16 27 3 40 18 25 7 36 17 26 20 23 4 39 11 32 13 30 8 35 1 42 9 34
1 38 4 0 0 558 0 0 69 1 4367 25 44 31 38 20 49 27 42 16 53 12 57 6 63 33 36 4 65 1 68 34 35 11 58 29 40 17 52 30 39 28 41 15 54 32 37 3 66
1 40 4 0 0 651 0 0 59 1 4367 27 32 7 52 13 46 1 58 14 45 6 53 3 56 19 40 26 33 2 57 4 55 25 34 29 30 17 42 23 36 5 54 18 41 16 43 22 37 12 47
1 42 4 0 0 755 0 0 47 1 4367 7 40 15 32 16 31 20 27 13 34 23 24 5 42 1 46 21 26 12 35 2 45 9 38 14 33 10 37 4 43 11 36 18 29 22 25 17 30 6 41 19 28
1 44 4 0 0 869 0 0 51 1 4367 16 35 18 33 10 41 2 49 11 40 20 31 17 34 12 39 4 47 25 26 23 28 15 36 21 30 3 48 6 45 7 44 5 46 9 42 24 27 1 50 8 43 22 29
1 46 4 0 0 994 0 0 66 1 4367 20 46 21 45 5 61 15 51 17 49 22 44 25 41 27 39 24 42 23 43 11 55 8 58 12 54 7 59 13 53 18 48 9 57 2 64 32 34 29 37 1 65 16 50 6 60
1 48 4 0 0 1131 0 0 75 1 4367 35 40 5 70 37 38 25 50 33 42 6 69 28 47 20 55 12 63 4 71 30 45 18 57 7 68 24 51 14 61 16 59 3 72 29 46 19 56 23 52 9 66 11 64 10 65 13 62
0 12 5 0 0 37 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0 0
0 13 5 0 0 49 0 0 1 1 4367 0 0 0 0 0 0 0 0 0 0 0 0 0
0 14 5 0 0 64 0 0 21 1 4367 19 2 1 20 18 3 16 5 6 15 0 0 9 12
0 15 5 0 0 83 0 0 27 1 4367 13 14 4 23 11 16 9 18 2 25 10 17 5 22 0
0 16 5 0 0 106 0 0 21 1 4367 3 18 10 11 2 19 7 14 9 12 6 15 1 20 8 13
0 17 5 0 0 134 0 0 19 1 4367 4 15 2 17 7 12 5 14 6 13 3 16 8 11 9 10 0
0 18 5 0 0 168 0 0 33 0 4367 14 19 12 21 16 17 6 27 4 29 3 30 2 31 10 23 9 24
0 19 5 0 0 207 0 0 23 1 4367 10 13 11 12 9 14 7 16 4 19 8 15 1 22 6 17 2 21 0
0 20 5 0 0 254 0 0 28 1 4367 4 24 7 21 6 22 3 25 2 26 11 17 9 19 14 14 8 20 13 15
0 21 5 0 0 308 0 0 38 1 4367 12 26 9 29 17 21 11 27 18 20 10 28 15 23 16 22 8 30 3 35 0
0 22 5 0 0 370 0 0 23 1 4367 5 18 11 12 1 22 4 19 9 14 7 16 10 13 8 15 2 21 3 20 6 17
0 23 5 0 0 442 0 0 21 1 4367 9 12 3 18 10 11 1 20 4 17 2 19 8 13 7 14 6 15 5 16 5 16 0
0 24 5 0 0 524 0 0 40 1 4367 5 35 11 29 17 23 19 21 6 34 13 27 1 39 10 30 14 26 15 25 3 37 0 0
0 25 5 0 0 617 0 0 41 1 4367 2 39 8 33 17 24 20 21 9 32 6 35 4 37 3 38 13 28 16 25 10 31 18 23 0
0 26 5 0 0 722 0 0 55 1 4367 27 28 20 35 5 50 8 47 23 32 22 33 21 34 19 36 18 37 25 30 13 42 4 51 2 53
0 27 5 0 0 840 0 0 35 1 4367 11 24 6 29 15 20 9 26 13 22 16 19 5 30 8 27 12 23 3 32 14 21 17 18 4 31 0
0 28 5 0 0 973 0 0 51 1 4367 17 34 18 33 5 46 23 28 24 27 15 36 12 39 22 29 19 32 6 45 20 31 8 43 2 49 3 48
0 29 5 0 0 1120 0 0 43 1 4367 20 23 12 31 13 30 8 35 18 25 14 29 1 42 5 38 17 26 7 36 3 40 9 34 10 33 11 32 0
0 30 5 0 0 1283 0 0 51 1 4367 17 34 1 50 20 31 11 40 5 46 6 45 9 42 8 43 23 28 14 37 16 35 7 44 21 30 2 49 10 41
0 31 5 0 0 1464 0 0 43 1 4367 20 23 13 30 5 38 4 39 3 40 9 34 19 24 1 42 2 41 8 35 14 29 11 32 7 36 21 22 6 37 0
1 12 5 0 0 22 0 0 1 0 4367 0 0 0 0 0 0 0 0 0 0 0 0
1 14 5 0 0 45 0 0 15 1 4367 4 11 6 9 1 14 3 12 5 10 2 13 7 8
1 16 5 0 0 82 0 0 27 1 4367 3 24 12 15 8 19 5 22 11 16 6 21 2 25 13 14
1 18 5 0 0 138 0 0 23 1 4367 11 12 3 20 8 15 6 17 5 18 10 13 1 22 9 14 2 21
1 20 5 0 0 217 0 0 27 1 4367 13 14 6 21 1 26 8 19 11 16 10 17 3 24 12 15 4 23 9 18
1 22 5 0 0 326 0 0 36 1 4367 13 23 1 35 3 33 18 18 17 19 2 34 15 21 11 25 7 29 4 32 10 26
1 24 5 0 0 470 0 0 36 1 4367 16 20 3 33 11 25 1 35 5 31 0 0 9 27 6 30 17 19 2 34 4 32 12 24
1 26 5 0 0 658 0 0 41 1 4367 17 24 20 21 4 37 8 33 10 31 16 25 15 26 1 40 19 22 9 32 3 38 11 30 12 29
1 28 5 0 0 896 0 0 47 1 4367 4 43 3 44 12 35 6 41 14 33 1 46 7 40 10 37 8 39 18 29 20 27 16 31 13 34 2 45
1 30 5 0 0 1193 0 0 44 1 4367 2 42 21 23 16 28 10 34 14 30 22 22 18 26 13 31 3 41 5 39 7 37 1 43 17 27 4 40 15 29
1 32 5 0 0 1558 0 0 38 1 4367 8 30 7 31 0 0 5 33 17 21 13 25 11 27 16 22 15 23 2 36 12 26 9 29 4 34 1 37 14 24 6 32
0 14 6 0 0 107 0 0 35 1 4367 14 21 8 27 1 34 10 25 13 22 6 29 9 26
0 15 6 0 0 147 0 0 18 1 4367 6 12 8 10 7 11 9 9 5 13 2 16 1 17 0
0 16 6 0 0 200 0 0 22 1 4367 4 18 3 19 10 12 1 21 2 20 5 17 9 13 8 14
0 17 6 0 0 269 0 0 19 1 4367 6 13 5 14 9 10 4 15 7 12 3 16 1 18 2 17 0
0 18 6 0 0 357 0 0 32 0 4367 10 22 12 20 8 24 15 17 3 29 6 26 7 25 0 0 1 31
0 19 6 0 0 467 0 0 31 1 4367 7 24 3 28 6 25 10 21 8 23 13 18 9 22 5 26 15 16 0
0 20 6 0 0 605 0 0 40 1 4367 12 28 5 35 13 27 8 32 6 34 19 21 10 30 20 20 15 25 11 29
0 21 6 0 0 775 0 0 48 1 4367 14 34 20 28 2 46 11 37 3 45 16 32 1 47 13 35 23 25 7 41 0
0 22 6 0 0 981 0 0 54 1 4367 6 48 27 27 26 28 3 51 10 44 24 30 11 43 21 33 1 53 14 40 12 42
0 23 6 0 0 1231 0 0 61 1 4367 13 48 6 55 24 37 8 53 18 43 1 60 21 40 2 59 14 47 27 34 4 57 0
0 24 6 0 0 1529 0 0 49 1 4367 17 32 20 29 5 44 18 31 1 48 23 26 9 40 3 46 2 47 10 39 11 38 7 42
0 25 6 0 0 1884 0 0 52 1 4367 11 41 23 29 25 27 18 34 24 28 13 39 4 48 15 37 10 42 20 32 12 40 3 49 0
1 14 6 0 0 58 0 0 19 1 4367 7 12 2 17 4 15 3 16 5 14 1 18 9 10
1 16 6 0 0 134 0 0 33 1 4367 3 30 11 22 2 31 9 24 6 27 7 26 16 17 12 21
1 18 6 0 0 267 0 0 44 1 4367 19 25 21 23 2 42 17 27 18 26 12 32 11 33 14 30 20 24
1 20 6 0 0 484 0 0 37 1 4367 9 28 3 34 11 26 10 27 18 19 13 24 1 36 6 31 15 22 16 21
1 22 6 0 0 820 0 0 39 1 4367 9 30 13 26 14 25 12 27 3 36 7 32 15 24 10 29 18 21 17 22 4 35
1 24 6 0 0 1318 0 0 69 1 4367 28 41 21 48 9 60 6 63 33 36 22 47 31 38 8 61 29 40 1 68 12 57 24 45
0 16 7 0 0 317 0 0 35 1 4367 10 25 7 28 4 31 17 18 1 34 3 32 2 33 16 19
0 17 7 0 0 452 0 0 25 1 4367 4 21 1 24 10 15 3 22 12 13 8 17 9 16 7 18 0
0 18 7 0 0 636 0 0 42 1 4367 20 22 3 39 17 25 1 41 12 30 4 38 19 23 16 26 8 34
0 19 7 0 0 884 0 0 87 0 4367 22 65 38 49 34 53 2 85 42 45 33 54 39 48 11 76 19 68 0
0 20 7 0 0 1211 0 0 60 1 4367 30 30 11 49 7 53 25 35 8 52 22 38 9 51 26 34 1 59 10 50
0 21 7 0 0 1637 0 0 38 1 4367 8 30 12 26 15 23 4 34 6 32 13 25 1 37 9 29 14 24 10 28 0
0 22 7 0 0 2186 0 0 39 1 4367 17 22 8 31 10 29 12 27 7 32 1 38 11 28 3 36 6 33 9 30 15 24
1 16 7 0 0 164 0 0 27 1 4367 9 18 10 17 11 16 2 25 3 24 8 19 7 20 6 21
1 18 7 0 0 408 0 0 29 0 4367 2 27 12 17 9 20 14 15 7 22 13 16 6 23 4 25 5 24
1 20 7 0 0 873 0 0 54 1 4367 11 43 15 39 10 44 13 41 18 36 20 34 2 52 5 49 9 45 26 28
1 22 7 0 0 1696 0 0 84 1 4367 29 55 2 82 8 76 5 79 33 51 18 66 37 47 34 50 27 57 22 62 21 63
0 18 8 0 0 972 0 0 37 1 4367 13 24 5 32 9 28 3 34 6 31 1 36 15 22 4 33 2 35
1 18 8 0 0 475 0 0 39 1 4367 3 36 10 29 9 30 12 27 4 35 8 31 5 34 18 21 1 38
1 20 8 0 0 1263 0 0 57 1 4367 22 35 3 54 15 42 12 45 21 36 4 53 1 56 25 32 19 38 23 34
1 20 9 0 0 1413 0 0 47 1 4367 2 45 15 32 16 31 22 25 11 36 14 33 7 40 1 46 4 43 3 44
0 48 3 0 0 133 0 0 44 1 124574 14 30 0 0 5 39 15 29 11 33 6 38 1 43 7 37 18 26 19 25 3 41 16 28 20 24 9 35 10 34 4 40 21 23 2 42 12 32 13 31 17 27 8 36 21 23 12 32
0 56 3 0 0 180 0 0 59 0 7781 11 48 6 53 9 50 24 35 18 41 26 33 16 43 27 32 25 34 21 38 4 55 5 54 29 30 28 31 22 37 10 49 19 40 8 51 23 36 2 57 20 39 7 52 17 42 15 44 1 58 3 56 13 46 14 45
0 75 3 0 0 320 0 0 53 1 124574 19 34 9 44 22 31 15 38 24 29 2 51 21 32 25 28 20 33 10 43 8 45 7 46 3 50 26 27 6 47 5 48 16 37 23 30 17 36 18 35 12 41 13 40 1 52 4 49 14 39 11 42 16 37 23 30 4 49 17 36 26 27 10 43 9 44 20 33 15 38 13 40 11 42 0
0 102 3 0 0 588 0 0 117 1 124574 25 92 58 59 40 77 17 100 52 65 5 112 10 107 23 94 44 73 28 89 20 97 4 113 56 61 55 62 12 105 26 91 57 60 1 116 24 93 31 86 51 66 35 82 16 101 36 81 39 78 41 76 8 109 54 63 45 72 49 68 30 87 21 96 14 103 43 74 34 83 13 104 15 102 11 106 3 114 38 79 32 85 27 90 7 110 2 115 53 64 18 99 33 84 42 75 19 98 22 95 47 70
0 26 6 0 0 2302 0 0 41 1 4367 4 37 13 28 20 21 14 27 2 39 9 32 15 26 10 31 18 23 6 35 3 38 19 22 7 34
0 27 6 0 0 2792 0 0 73 1 4367 4 69 16 57 30 43 17 56 3 70 9 64 25 48 24 49 14 59 21 52 34 39 19 54 20 53 0
1 26 6 0 0 2030 0 0 72 1 4367 11 61 15 57 22 50 9 63 1 71 27 45 3 69 28 44 17 55 33 39 0 0 5 67 26 46
1 28 6 0 0 3019 0 0 59 1 4367 17 42 3 56 21 38 27 32 8 51 25 34 7 52 9 50 14 45 15 44 23 36 28 31 6 53 18 41
0 23 7 0 0 2884 0 0 136 1 4367 102 34 103 33 130 6 16 120 7 129 131 5 66 70 24 112 14 122 107 29 74 62 0
1 24 7 0 0 3066 0 0 105 1 4367 4 101 23 82 37 68 32 73 51 54 19 86 33 72 11 94 45 60 30 75 43 62 42 63
1 22 8 0 0 2884 0 0 43 1 4367 10 33 9 34 7 36 1 42 20 23 2 41 18 25 8 35 19 24 5 38 14 29
0 36 4 0 0 483 35 0 32 0 44573 7 25 11 21 4 28 14 18 16 16 5 27 12 20 13 19 10 22 6 26 3 29 8 24 1 31 9 23 2 30 15 17 3 29 13 19
0 36 4 0 0 481 45 0 40 0 44573 4 36 0 0 16 24 5 35 8 32 18 22 9 31 15 25 6 34 13 27 3 37 1 39 12 28 17 23 19 21 2 38 7 33 14 26
0 36 4 0 0 478 54 0 53 0 44573 14 39 15 38 9 44 21 32 25 28 6 47 8 45 10 43 17 36 5 48 4 49 1 52 24 29 20 33 12 41 26 27 19 34 2 51
0 36 4 0 0 477 68 0 34 0 44573 11 23 5 29 7 27 4 30 14 20 15 19 12 22 13 21 8 26 17 17 1 33 16 18 10 24 3 31 6 28 9 25 2 32 15 19
0 36 4 0 0 471 76 0 67 0 44573 32 35 15 52 20 47 6 61 7 60 1 66 17 50 23 44 29 38 33 34 27 40 19 48 28 39 12 55 10 57 31 36 5 62 9 58
1 36 4 0 0 447 96 0 74 0 44573 4 70 7 67 16 58 10 64 17 57 28 46 27 47 20 54 36 38 19 55 32 42 12 62 14 60 21 53 29 45 37 37 3 71 8 66
1 36 4 0 0 435 147 0 29 0 44573 10 19 5 24 2 27 6 23 9 20 13 16 3 26 8 21 1 28 12 17 14 15 11 18 4 25 7 22 14 15 6 23 2 27 5 24
1 36 4 0 0 422 202 0 60 0 44573 14 46 1 59 23 37 7 53 24 36 11 49 17 43 29 31 19 41 28 32 10 50 16 44 21 39 2 58 25 35 3 57 26 34 6 54
1 36 4 0 0 419 210 0 52 0 44573 9 43 19 33 8 44 10 42 20 32 12 40 25 27 14 38 3 49 13 39 18 34 15 37 22 30 11 41 2 50 4 48 6 46 0 0
1 36 4 0 0 417 220 0 52 0 44573 8 44 2 50 25 27 20 32 16 36 26 26 18 34 19 33 4 48 24 28 11 41 23 29 22 30 12 40 15 37 3 49 21 31 10 42
1 36 4 0 0 412 236 0 58 0 44573 1 57 4 54 12 46 25 33 14 44 21 37 3 55 16 42 29 29 9 49 20 38 18 40 28 30 6 52 7 51 17 41 23 35 15 43
1 36 4 0 0 409 250 0 34 0 44573 12 22 6 28 7 27 4 30 0 0 9 25 5 29 14 20 8 26 2 32 15 19 16 18 10 24 13 21 3 31 1 33 11 23 13 21
1 36 4 0 0 405 262 0 50 0 44573 8 42 15 35 9 41 11 39 0 0 20 30 5 45 2 48 17 33 19 31 22 28 3 47 1 49 13 37 6 44 24 26 12 38 4 46
1 36 4 0 0 399 275 0 66 0 44573 19 47 3 63 5 61 2 64 28 38 10 56 32 34 18 48 12 54 8 58 21 45 13 53 14 52 25 41 7 59 16 50 4 62 20 46
1 36 4 0 0 395 297 0 49 0 44573 24 25 15 34 10 39 5 44 19 30 7 42 16 33 13 36 20 29 22 27 11 38 2 47 9 40 23 26 18 31 1 48 4 45 12 37
1 36 4 0 0 382 354 0 38 0 44573 19 19 1 37 14 24 7 31 10 28 8 30 11 27 9 29 2 36 16 22 3 35 4 34 18 20 6 32 17 21 5 33 12 26 15 23
1 36 4 0 0 380 362 0 38 0 44573 19 19 1 37 14 24 7 31 10 28 8 30 11 27 9 29 2 36 16 22 3 35 4 34 18 20 6 32 17 21 5 33 12 26 15 23
1 36 4 0 0 378 365 0 27 0 44573 12 15 11 16 1 26 3 24 8 19 7 20 4 23 5 22 6 21 9 18 13 14 10 17 2 25 2 25 12 15 7 20 4 23 9 18
1 36 4 0 0 367 398 0 33 0 44573 6 27 13 20 23 10 24 9 28 5 25 8 8 25 1 32 24 9 11 22 20 13 29 4 11 22 14 19 16 17 14 19 3 30 6 27
0 32 5 3 15 1664 0 0 1024 1 131 58 966 92 932 432 592 491 533 368 656 97 927 118 906 129 895 361 663 304 720 281 743 158 866 259 765 348 676 37 987 169 855
0 33 5 3 15 1883 0 0 1024 1 131 85 939 447 577 200 824 335 689 434 590 3 1021 329 695 122 902 256 768 340 684 83 941 362 662 404 620 241 783 312 712 494 530 0
0 34 5 3 15 2124 0 0 1024 1 131 518 506 158 866 276 748 593 431 99 925 68 956 392 632 432 592 670 354 379 645 576 448 967 57 151 873 535 489 376 648 971 53 509 515
1 34 5 3 15 2002 0 0 1024 0 131 286 738 99 925 39 985 205 819 494 530 60 964 362 662 87 937 196 828 282 742 380 644 455 569 309 715 262 762 478 546 38 986 133 891
0 35 5 3 15 2387 0 0 1024 0 131 51 973 739 285 322 702 654 370 135 889 532 492 721 303 101 923 122 902 437 587 380 644 813 211 568 456 918 106 352 672 1006 18 43 981 0
0 36 5 3 15 2673 0 0 1024 1 131 116 908 446 578 339 685 140 884 399 625 376 648 131 893 415 609 88 936 166 858 196 828 103 921 63 961 235 789 333 691 106 918 27 997 492 532
1 36 5 3 15 2533 0 0 1024 1 131 192 832 14 1010 290 734 139 885 275 749 274 750 75 949 369 655 421 603 85 939 491 533 375 649 71 953 486 538 218 806 468 556 213 811 295 729
0 37 5 3 15 2985 0 0 1024 1 131 377 647 284 740 878 146 644 380 560 464 610 414 233 791 983 41 736 288 760 264 405 619 756 268 24 1000 865 159 773 251 474 550 323 701 948 76 0
0 38 5 3 15 3324 0 0 2048 1 131 315 1733 858 1190 896 1152 100 1948 509 1539 328 1720 698 1350 583 1465 264 1784 161 1887 485 1563 446 1602 318 1730 530 1518 741 1307 972 1076 979 1069 424 1624 939 1109
1 38 5 3 15 3163 0 0 2048 1 131 506 1542 1291 757 1944 104 656 1392 1709 339 315 1733 434 1614 1682 366 1241 807 1715 333 263 1785 1894 154 1784 264 854 1194 688 1360 946 1102 1516 532 1123 925 791 1257
0 39 5 3 15 3690 0 0 2048 1 131 169 1879 45 2003 459 1589 378 1670 376 1672 314 1734 118 1930 446 1602 785 1263 978 1070 648 1400 990 1058 159 1889 972 1076 223 1825 781 1267 198 1850 931 1117 476 1572 0
0 40 5 3 15 4087 0 0 2048 1 131 1615 433 1486 562 431 1617 1660 388 397 1651 807 1241 1922 126 421 1627 2015 33 872 1176 1095 953 1950 98 1036 1012 309 1739 1640 408 772 1276 680 1368 896 1152 208 1840 357 1691
1 40 5 3 15 3904 0 0 2048 1 131 1627 421 1681 367 1059 989 1436 612 1296 752 967 1081 1434 614 406 1642 1432 616 1442 606 840 1208 235 1813 990 1058 1847 201 409 1639 1156 892 104 1944 524 1524 637 1411 1891 157
0 41 5 3 15 4514 0 0 2048 1 131 1194 854 738 1310 1220 828 1911 137 432 1616 1561 487 1803 245 1321 727 672 1376 1675 373 346 1702 1629 419 439 1609 45 2003 1464 584 1406 642 1024 1024 219 1829 1414 634 957 1091 0
0 42 5 3 15 4974 0 0 2048 1 131 84 1964 337 1711 904 1144 764 1284 935 1113 474 1574 481 1567 242 1806 389 1659 113 1935 615 1433 723 1325 661 1387 996 1052 862 1186 1 2047 790 1258 657 1391 667 1381 464 1584 506 1542
1 42 5 3 15 4768 0 0 2048 1 131 756 1292 998 1050 189 1859 1017 1031 430 1618 11 2037 81 1967 545 1503 95 1953 427 1621 644 1404 795 1253 172 1876 501 1547 639 1409 1021 1027 896 1152 170 1878 576 1472 1000 1048 138 1910
0 43 5 3 15 5469 0 0 2048 1 131 327 1721 129 1919 1712 336 611 1437 1356 692 1008 1040 854 1194 828 1220 313 1735 161 1887 996 1052 1952 96 521 1527 978 1070 287 1761 1387 661 1654 394 2021 27 937 1111 1066 982 1260 788 0
0 44 5 3 15 6000 0 0 2048 1 131 409 1639 926 1122 68 1980 988 1060 943 1105 87 1961 504 1544 566 1482 273 1775 666 1382 892 1156 259 1789 1013 1035 783 1265 193 1855 570 1478 981 1067 140 1908 328 1720 652 1396 235 1813 7 2041
1 44 5 3 15 5767 0 0 2048 1 131 715 1333 220 1828 347 1701 272 1776 235 1813 594 1454 295 1753 701 1347 102 1946 344 1704 901 1147 144 1904 252 1796 190 1858 47 2001 945 1103 572 1476 781 1267 506 1542 265 1783 974 1074 277 1771
0 45 5 3 15 6568 0 0 4096 1 131 1586 2510 720 3376 2442 1654 170 3926 476 3620 707 3389 427 3669 1843 2253 154 3942 1825 2271 3424 672 2185 1911 3581 515 2644 1452 591 3505 855 3241 2642 1454 2800 1296 2792 1304 1455 2641 1655 2441 2387 1709 0
1 46 5 3 15 6916 0 0 4096 1 131 1771 2325 2621 1475 3424 672 380 3716 3284 812 2395 1701 1705 2391 2477 1619 3842 254 3503 593 3603 493 1726 2370 1932 2164 2476 1620 2723 1373 3256 840 1081 3015 2737 1359 1012 3084 1363 2733 3859 237 1062 3034 659 3437
0 49 4 3 15 1239 0 0 512 1 131 33 479 254 258 7 505 22 490 92 420 202 310 96 416 206 306 149 363 125 387 28 484 4 508 14 498 58 454 176 336 250 262 207 305 113 399 27 485 131 381 62 450 81 431 24 488 25 487 0
0 50 4 3 15 1316 0 0 512 0 131 367 145 458 54 175 337 232 280 105 407 466 46 188 324 420 92 182 330 19 493 475 37 306 206 146 366 253 259 329 183 397 115 284 228 26 486 271 241 124 388 482 30 332 180 226 286 445 67 321 191
0 51 4 3 15 1396 0 0 512 1 131 127 385 146 366 241 271 4 508 56 456 30 482 21 491 108 404 220 292 231 281 171 341 58 454 192 320 208 304 115 397 57 455 205 307 131 381 145 367 62 450 118 394 188 324 55 457 34 478 252 260 0
0 53 4 3 15 1565 0 0 1024 1 131 97 927 150 874 35 989 363 661 421 603 224 800 102 922 107 917 183 841 447 577 167 857 492 532 6 1018 496 528 111 913 473 551 285 739 45 979 257 767 138 886 298 726 2 1022 370 654 459 565 404 620 100 924 0
0 54 4 3 15 1655 0 0 1024 1 131 450 574 564 460 306 718 997 27 917 107 354 670 323 701 920 104 672 352 890 134 976 48 375 649 715 309 413 611 515 509 473 551 878 146 365 659 231 793 278 746 476 548 961 63 992 32 970 54 270 754 1005 19 402 622
0 55 4 3 15 1749 0 0 1024 0 131 299 725 118 906 234 790 951 73 575 449 669 355 35 989 999 25 499 525 706 318 81 943 721 303 240 784 693 331 69 955 340 684 813 211 501 523 869 155 254 770 702 322 903 121 463 561 573 451 343 681 60 964 612 412 0
0 56 4 3 15 1845 0 0 1024 1 131 110 914 353 671 442 582 86 938 365 659 334 690 389 635 354 670 55 969 247 777 120 904 190 834 74 950 457 567 468 556 126 898 327 697 111 913 390 634 93 931 357 667 4 1020 508 516 360 664 195 829 67 957 28 996 189 835
0 59 4 3 15 2156 0 0 1024 1 131 321 703 5 1019 500 524 3 1021 238 786 227 797 377 647 208 816 104 920 387 637 273 751 474 550 357 667 396 628 4 1020 455 569 506 518 405 619 204 820 490 534 115 909 376 648 1 1023 73 951 501 523 295 729 283 741 158 866 2 1022 0
0 60 4 3 15 2268 0 0 1024 1 131 87 937 435 589 890 134 301 723 410 614 733 291 683 341 528 496 20 1004 572 452 619 405 730 294 241 783 280 744 264 760 995 29 863 161 361 663 892 132 668 356 475 549 704 320 630 394 103 921 370 654 165 859 783 241 741 283 187 837 396 628
0 61 4 3 15 2382 0 0 1024 1 131 346 678 96 928 113 911 73 951 431 593 143 881 56 968 249 775 486 538 124 900 418 606 32 992 327 697 162 862 380 644 125 899 460 564 375 649 449 575 325 699 361 663 300 724 205 819 71 953 202 822 74 950 259 765 130 894 436 588 362 662 0
0 63 4 3 15 2624 0 0 1024 1 131 246 778 67 957 84 940 316 708 232 792 162 862 490 534 60 964 416 608 196 828 71 953 134 890 27 997 40 984 448 576 287 737 212 812 178 846 119 905 195 829 245 779 503 521 46 978 206 818 453 571 511 513 310 714 157 867 43 981 47 977 353 671 0
0 64 4 3 15 2750 0 0 1024 1 131 262 762 66 958 71 953 33 991 452 572 108 916 79 945 235 789 426 598 350 674 173 851 18 1006 15 1009 155 869 471 553 117 907 62 962 109 915 370 654 460 564 482 542 177 847 502 522 209 815 424 600 448 576 457 567 167 857 27 997 351 673 116 908 341 683
0 65 4 3 15 2881 0 0 1024 1 131 117 907 219 805 236 788 115 909 188 836 470 554 102 922 160 864 8 1016 398 626 319 705 4 1020 121 903 306 718 264 760 140 884 133 891 158 866 481 543 512 512 511 513 138 886 388 636 79 945 64 960 349 675 393 631 461 563 311 713 419 605 313 711 74 950 0
0 68 4 3 15 3297 0 0 2048 1 131 645 1403 883 1165 629 1419 825 1223 696 1352 575 1473 979 1069 596 1452 218 1830 879 1169 814 1234 204 1844 713 1335 57 1991 474 1574 350 1698 288 1760 180 1868 92 1956 326 1722 770 1278 94 1954 686 1362 780 1268 952 1096 809 1239 394 1654 813 1235 646 1402 10 2038 286 1762 535 1513 852 1196 412 1636
0 69 4 3 15 3444 0 0 2048 1 131 492 1556 449 1599 549 1499 134 1914 72 1976 6 2042 545 1503 908 1140 300 1748 704 1344 47 2001 157 1891 870 1178 441 1607 271 1777 481 1567 487 1561 302 1746 918 1130 517 1531 628 1420 233 1815 638 1410 568 1480 497 1551 775 1273 540 1508 685 1363 3 2045 836 1212 280 1768 315 1733 460 1588 490 1558 0
0 70 4 3 15 3595 0 0 2048 1 131 925 1123 732 1316 939 1109 557 1491 123 1925 64 1984 852 1196 296 1752 133 1915 695 1353 586 1462 506 1542 432 1616 87 1961 591 1457 623 1425 521 1527 740 1308 451 1597 139 1909 527 1521 882 1166 550 1498 514 1534 194 1854 399 1649 191 1857 473 1575 502 1546 190 1858 304 1744 663 1385 806 1242 443 1605 572 1476
0 73 4 3 15 4076 0 0 2048 1 131 605 1443 1870 178 2000 48 1873 175 1558 490 1893 155 1302 746 813 1235 1886 162 491 1557 580 1468 1546 502 1466 582 366 1682 1163 885 143 1905 1078 970 312 1736 1237 811 60 1988 1327 721 1238 810 76 1972 1139 909 1634 414 882 1166 1657 391 137 1911 1439 609 1665 383 1652 396 49 1999 1421 627 292 1756 384 1664 1230 818 0
0 129 3 3 15 937 0 0 512 1 131 119 393 144 368 386 126 447 65 462 50 390 122 255 257 44 468 493 19 229 283 411 101 455 57 203 309 418 94 28 484 471 41 149 363 452 60 83 429 197 315 323 189 422 90 459 53 126 386 239 273 180 332 370 142 345 167 472 40 70 442 154 358 183 329 332 180 288 224 436 76 131 381 10 502 273 239 89 423 35 477 227 285 433 79 413 99 129 383 15 497 139 373 368 144 22 490 487 25 508 4 181 331 116 396 403 109 25 487 476 36 215 297 415 97 145 367 429 83 355 157 382 130 372 140 287 225 246 266 0
0 156 3 3 15 1367 0 0 512 1 131 175 337 132 380 102 410 100 412 37 475 27 485 225 287 38 474 3 509 26 486 40 472 29 483 216 296 166 346 0 0 222 290 254 258 203 309 246 266 200 312 213 299 221 291 113 399 11 501 17 495 130 382 229 283 31 481 24 488 16 496 73 439 59 453 231 281 75 437 44 468 137 375 150 362 117 395 48 464 67 445 6 506 191 321 80 432 126 386 13 499 195 317 79 433 174 338 234 278 178 334 96 416 74 438 127 385 77 435 204 308 164 348 147 365 23 489 183 329 128 384 88 424 125 387 121 391 72 440 47 465 63 449 4 508 136 376 154 358 233 279 157 355 20 492 116 396 106 406 10 502 104 408 78 434 173 339
0 183 3 3 15 1878 0 0 1024 1 131 794 230 760 264 1013 11 624 400 151 873 266 758 369 655 70 954 1008 16 917 107 1 1023 480 544 491 533 837 187 226 798 331 693 288 736 374 650 907 117 24 1000 28 996 723 301 888 136 196 828 34 990 657 367 599 425 705 319 639 385 499 525 1019 5 969 55 755 269 104 920 984 40 396 628 960 64 492 532 859 165 357 667 58 966 329 695 526 498 364 660 576 448 550 474 541 483 30 994 106 918 999 25 829 195 175 849 869 155 43 981 972 52 773 251 393 631 978 46 33 991 871 153 897 127 218 806 353 671 487 537 542 482 857 167 733 291 968 56 182 842 879 145 356 668 483 541 427 597 515 509 280 744 613 411 83 941 40 984 316 708 294 730 958 66 318 706 690 334 114 910 985 39 257 767 641 383 485 539 514 510 80 944 861 163 0
0 210 3 3 15 2470 0 0 1024 0 131 304 720 425 599 269 755 448 576 1 1023 347 677 271 753 79 945 41 983 35 989 306 718 25 999 350 674 366 658 289 735 297 727 249 775 31 993 261 763 440 584 353 671 113 911 479 545 421 603 280 744 238 786 252 772 413 611 339 685 454 570 277 747 29 995 502 522 499 525 363 661 4 1020 443 581 126 898 66 958 2 1022 497 527 311 713 498 526 358 666 437 587 216 808 200 824 370 654 187 837 500 524 50 974 432 592 325 699 3 1021 245 779 149 875 51 973 290 734 455 569 476 548 320 704 172 852 359 665 490 534 212 812 322 702 505 519 282 742 108 916 36 988 20 1004 43 981 294 730 318 706 9 1015 53 971 374 650 506 518 60 964 97 927 485 539 442 582 356 668 401 623 372 652 82 942 110 914 381 643 156 868 385 639 201 823 152 872 452 572 470 554 205 819 77 947 419 605 133 891 240 784 234 790 472 552 112 912 321 703 161 863 232 792
'''
def coverage(seen):
    PURE.clear()
    PURE.update(seen)
    closed=0
    methods=[0,0,0]
    pending=[]
    for s in (0,1):
        for k in range(4,50):
            stop=4000 if k in (4,5) else 10000
            for n in range(2*k+2,stop,s+1):
                if (s,n,k,0) in seen or (not s and (k,n)==(4,10)):
                    methods[0]+=1
                elif not decide(s,n,k):
                    methods[1]+=1
                elif k==4 and 49<=n<310:
                    r,d=divmod(D(s,n,4),T(s,n,4))
                    bad=[z for z in range(r,r+1+int(d>0)) if branches(s,n,4,z) and multi(s,n,z)]
                    if bad:
                        pending.append((s,n,k,bad))
                        continue
                    methods[2]+=1
                else:
                    pending.append((s,n,k))
                    continue
                closed+=1
    print('Higher-degree finite formats',closed,'by matrices/exceptions, ordinary cuts, cluster cuts',methods,flush=True)
    if pending:print('Unresolved',pending,flush=True)
    print('REMAINING_OPEN_FORMATS =',len(pending),flush=True)
    assert not pending and closed==sum(methods)

if __name__=='__main__':
    small_checks()
    square_rectangles()
    seen=matrix_tests()
    coverage(seen)
