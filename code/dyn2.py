import numpy as np, json, inspect, baseline_dynesty as bd
d=np.load('../data/results/demo_data.npy'); mct=json.load(open('../data/results/demo.json'))['mct_scan']
src=inspect.getsource(bd.run).replace('sample="rwalk", walks=100, bound="multi"','sample="rslice", slices=20, bound="multi"')
ns={}; exec("import time, numpy as np, dynesty\nimport toybns as t\nF=t.FREQS\n"+src, ns)
b=ns['run'](d,mct,nlive=2000,seed=7); print(b['logZ'],b['dlogZ'],b['time'],b['ncall'])
np.savez('../data/results/demo_dynesty_rslice.npz', theta=b['theta'], weights=b['weights'], logZ=b['logZ'], dlogZ=b['dlogZ'], time=b['time'], ncall=b['ncall'])
