from pathlib import Path
import numpy as np,tifffile,hashlib,json
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime,timedelta
out=Path('/tmp/bvr_extra_comparison'); base=Path('/Users/anniepflaum/lab317/data/raw/asi/images/blue/BVR')
extra=tifffile.imread('/Users/anniepflaum/Downloads/ARI260210_09125495_16bit.tif')
hashes={hashlib.sha256(a.tobytes()).hexdigest():i for i,a in enumerate(extra)}
y,x=np.mgrid[:64,:64]; mask=(x-31.5)**2+(y-31.5)**2<25**2
Y,X=np.mgrid[:512,:512]; maskfull=(X-255.5)**2+(Y-255.5)**2<200**2

def small(a): return a.reshape(64,8,64,8).mean((1,3)).astype('f4')
def feat(a):
 a=gaussian_filter(a,0.6)-gaussian_filter(a,4); a=a[mask]; a-=a.mean();return a/np.linalg.norm(a)
def stars(a):
 a=gaussian_filter(a,1)-gaussian_filter(a,5); a=a[maskfull]; a-=a.mean();return a/np.linalg.norm(a)
e=np.array([small(a) for a in extra]); ef=np.array([feat(a) for a in e]); em=extra.mean(0); esf=stars(em)
rows=[]; imgs=[]; exact=[]; means=[]; times=[]; sr=[]
for path in sorted(base.glob('*.tif')):
 fields=dict(l.split(maxsplit=1) for l in path.with_suffix('.log').read_text().splitlines())
 start=datetime.fromisoformat(fields['Date']+'T'+fields['TimeStart']);cad=float(fields['ImageCadence(s)'])
 with tifffile.TiffFile(path) as t:
  acc=np.zeros((512,512)); n=0
  for i,p in enumerate(t.pages):
   a=p.asarray(); h=hashlib.sha256(a.tobytes()).hexdigest()
   if h in hashes: exact.append([hashes[h],path.name,i])
   imgs.append(small(a));rows.append((path.name,i,(start+timedelta(seconds=i*cad)).isoformat()))
   acc+=a;n+=1
   if n==100 or i==len(t.pages)-1:
    m=acc/n; means.append(m); times.append(start+timedelta(seconds=(i-(n-1)/2)*cad));sr.append(float(stars(m)@esf));acc[:]=0;n=0
   if i%1000==0:print(path.name,i,flush=True)
rf=np.array([feat(a) for a in imgs]); scores=ef@rf.T
np.savez(out/'full.npz',images=imgs,rows=np.array(rows),scores=scores,means=means,star_scores=sr,times=np.array([t.isoformat() for t in times]))
ids=np.argsort(scores.mean(0))[-10:][::-1]
result={'exact_matches':exact,'best_mean_frame_matches':[{'file':rows[j][0],'index':rows[j][1],'time_utc':rows[j][2],'mean_correlation':float(scores[:,j].mean())} for j in ids], 'star_best':[(times[j].isoformat(),sr[j]) for j in np.argsort(sr)[-5:][::-1]]}
# Pick the nearest frames on either side of gap.
for name,idx in [('before_gap',3990),('after_gap',3991)]:result[name]={'time':rows[idx][2],'mean_correlation':float(scores[:,idx].mean())}
(out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
fig,axs=plt.subplots(2,4,figsize=(16,8))
# Mean images: extra, earliest known, pre-gap, post-gap.
views=[em,means[0],means[39],means[40]]
labels=['Extra TIFF: mean of 100 frames','Known: first 100 frames, ~09:20 UTC','Known: last 91 frames before gap','Known: first 100 frames after gap']
for ax,a,label in zip(axs[0],views,labels):
 lo,hi=np.percentile(a[maskfull],[5,99]);ax.imshow(a,cmap='gray',vmin=lo,vmax=hi);ax.set_title(label,fontsize=10);ax.axis('off')
for ax,a in zip(axs[1,:3],views[:3]):
 hp=gaussian_filter(a,1)-gaussian_filter(a,5);lo,hi=np.percentile(hp[maskfull],[2,99.7]);ax.imshow(hp,cmap='gray',vmin=lo,vmax=hi);ax.set_title('Star / fine-structure comparison');ax.axis('off')
ax=axs[1,3];tt=[datetime.fromisoformat(r[2]) for r in rows];ax.plot(tt,scores.mean(0),label='Mean single-frame structure',lw=.7);ax.axvline(datetime(2026,2,10,10,20),color='r',ls='--',label='Gap');import matplotlib.dates as mdates
ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'));ax.set_ylabel('Normalized spatial correlation');ax.set_xlabel('Known UTC, 2026-02-10');ax.legend(fontsize=7);ax.grid(alpha=.3)
fig.suptitle('BVR blue extra TIFF vs both known stacks (all 7,982 reference frames)');fig.tight_layout();fig.savefig(out/'comparison.png',dpi=160)
