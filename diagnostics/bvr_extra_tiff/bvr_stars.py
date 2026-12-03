import numpy as np,tifffile,json
from scipy.ndimage import gaussian_filter,maximum_filter
from datetime import datetime,timedelta
from pathlib import Path
out=Path('/tmp/bvr_extra_comparison');z=np.load(out/'full.npz');e=tifffile.imread('/Users/anniepflaum/Downloads/ARI260210_09125495_16bit.tif').mean(0)
def hp(a):return gaussian_filter(a,1)-gaussian_filter(a,5)
def center(a,x,y,r=4):
 x,y=int(round(x)),int(round(y));p=a[y-r:y+r+1,x-r:x+r+1];iy,ix=np.unravel_index(np.argmax(p),p.shape);x+=ix-r;y+=iy-r
 p=a[y-2:y+3,x-2:x+3].copy();p=np.maximum(p-np.median(p),0);yy,xx=np.mgrid[y-2:y+3,x-2:x+3];return np.array([(xx*p).sum()/p.sum(),(yy*p).sum()/p.sum()])
h=hp(z['means'][0]);he=hp(e);y,x=np.mgrid[:512,:512];m=((x-256)**2+(y-256)**2<180**2)&(h==maximum_filter(h,15));yy,xx=np.where(m);ids=np.argsort(h[m])[-12:][::-1]
times=[datetime.fromisoformat(t) for t in z['times'][:7]];t=np.array([(v-times[0]).total_seconds() for v in times]);rows=[]
for i in ids:
 pos=center(h,xx[i],yy[i]);ep=center(he,*pos,r=9);positions=[]
 for a in z['means'][:7]:
  pos=center(hp(a),*pos);positions.append(pos)
 positions=np.array(positions);v,b=np.polyfit(t,positions,1);dt=float(np.dot(ep-b,v)/np.dot(v,v));err=float(np.linalg.norm(ep-(b+v*dt)))
 rows.append({'known_xy':positions[0].tolist(),'extra_xy':ep.tolist(),'estimated_extra_midtime_utc':(times[0]+timedelta(seconds=dt)).isoformat(),'offset_seconds':dt,'perpendicular_residual_px':err})
valid=[r['offset_seconds'] for r in rows if r['perpendicular_residual_px']<.6]
result={'method':'Linear extrapolation of 12 star centroids from first seven known 100-frame means; approximate timing only','stars':rows,'median_extra_midtime_utc':(times[0]+timedelta(seconds=float(np.median(valid)))).isoformat(),'star_estimate_spread_seconds':float(np.std(valid)),'accepted_stars':len(valid)}
(out/'star_timing.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
