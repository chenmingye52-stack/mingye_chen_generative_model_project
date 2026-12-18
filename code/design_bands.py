import numpy as np, torch, toybns as t
rng=np.random.default_rng(0)
# residual phase after heterodyning with the prior centre, worst case over prior draws
n=4000
mct=rng.uniform(*t.MC_HYPER,n)
th=t.sample_prior(n,mct,rng)
f=t.FREQS
psi=t.phase(f[None],th[:,0:1],th[:,1:2],th[:,5:6],th[:,4:5])
res=psi - t.phase0(f[None],mct[:,None])
dres=np.abs(np.diff(res,axis=1))  # phase change per native bin
worst=np.percentile(dres,99.9,axis=0)
# raw (not heterodyned): phase change per bin
draw=np.abs(np.diff(psi,axis=1)); print("raw phase change per bin: max %.1f rad, at f=40: %.1f"%(draw.max(),draw[:,0].max()))
print("heterodyned residual change per bin: max %.3f"%worst.max())
tol=0.6
# greedy bands with widths 2^k native bins
edges=[0]; widths=[]
i=0
while i < t.NF:
    k=0
    while True:
        w=2**(k+1)
        if i+w>t.NF: break
        if worst[i:i+w-1].sum()>tol: break
        k+=1
    w=2**k; widths.append(w); i+=w
widths=np.array(widths)
print("compressed bins:",len(widths),"from",t.NF, "factor %.1f"%(t.NF/len(widths)))
np.save("band_widths.npy",widths)
# info retained
def compress(h,widths):
    out=[];i=0
    for w in widths: out.append(h[...,i:i+w].mean(-1)*np.sqrt(w)); i+=w
    return np.stack(out,-1)
h=t.waveform_torch(torch.tensor(th)).numpy()
het=h*np.exp(1j*t.phase0(f[None],mct[:,None]))
c=compress(het,widths)
frac=(np.abs(c)**2).sum(1)/(np.abs(h)**2).sum(1)
print("SNR^2 retained: min %.4f median %.4f"%(frac.min(),np.median(frac)))
c2=compress(h,widths); frac2=(np.abs(c2)**2).sum(1)/(np.abs(h)**2).sum(1)
print("same bands WITHOUT heterodyning: median %.4f"%np.median(frac2))
