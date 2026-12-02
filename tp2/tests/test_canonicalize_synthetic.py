import numpy as np, sys
sys.path.insert(0,'src')
from tp2.data import canonicalize_volume, make_split
import pandas as pd
rng=np.random.default_rng(0)
V=rng.random((20,24,28)).astype(np.float32)   # (z,y,x), 1 mm, world coord = index (x,y,z)
Z,Y,X=V.shape
def acquire(iop, order_axes, n, shuffle=True):
    iop=np.array(iop,float); rd,cd=iop[:3],iop[3:]; nrm=np.cross(rd,cd)
    # tamanho do array (k,r,c) inferido pelos eixos dominantes
    dims={0:X,1:Y,2:Z}
    K=dims[int(np.argmax(abs(nrm)))]; R=dims[int(np.argmax(abs(cd)))]; Cc=dims[int(np.argmax(abs(rd)))]
    # origem: canto onde todos os índices crescem na direção do vetor
    corner=np.array([0 if v>=0 else d-1 for v,d in zip(nrm+0,[X,Y,Z])],float)
    def org(vecs):
        o=np.zeros(3)
        for ax,dd in zip(range(3),[X,Y,Z]):
            neg=any(v[ax]<0 for v in vecs); o[ax]=dd-1 if neg else 0
        return o
    o=org([nrm,cd,rd])
    arrs=[];ipps=[]
    for k in range(K):
        A=np.zeros((R,Cc),np.float32)
        for r in range(R):
            for c in range(Cc):
                w=o+k*nrm+r*cd+c*rd
                x,y,z=np.round(w).astype(int); A[r,c]=V[z,y,x]
        arrs.append(A); ipps.append(o+k*nrm)
    idx=rng.permutation(K) if shuffle else np.arange(K)
    return [arrs[i] for i in idx],[ipps[i] for i in idx]
cases={"axial":[1,0,0,0,1,0],"sagittal":[0,1,0,0,0,-1],"coronal":[1,0,0,0,0,-1],"axial_flipped":[-1,0,0,0,-1,0]}
for name,iop in cases.items():
    arrs,ipps=acquire(iop,None,0)
    vol,sp,plane=canonicalize_volume(arrs,iop,ipps,(1,1))
    # orientação esperada: comparar com V (pode diferir por flip de eixo de y/x se a convenção LPS deixa); testamos igualdade exata
    ok=vol.shape==V.shape and np.allclose(vol,V)
    print(name,plane,vol.shape,sp,"IGUAL" if ok else "DIFERENTE")
