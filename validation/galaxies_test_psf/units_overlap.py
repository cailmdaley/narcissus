"""How much of the Euclid overlap each production unit of v2.1.0-rc.2 holds, largest first.

usage: units_overlap.py FOOTPRINT.npz TILES.fits PANDO_FOOTPRINT_DIR"""
import csv
import sys
from pathlib import Path
import healpy as hp, numpy as np
from astropy.table import Table
D=Path(sys.argv[3]); NS=4096
F=np.load(sys.argv[1])['fraction']; t=Table.read(sys.argv[2])
seen=[]
for a,d,w in zip(*(np.array(t[k],float) for k in ('RA_AVERAGE','DEC_AVERAGE','FILLING_FACTOR'))):
    if w>.5:
        p=hp.query_disc(NS,hp.ang2vec(a,d,lonlat=True),np.radians(.4)); lon,lat=hp.pix2ang(NS,p,lonlat=True)
        seen.append(p[(abs(((lon-a+180)%360-180)*np.cos(np.radians(d)))<.267)&(abs(lat-d)<.267)])
p=np.unique(np.concatenate(seen)); f=F[hp.vec2pix(512,*hp.pix2vec(NS,p))]; lon,lat=hp.pix2ang(NS,p,lonlat=True)
y=np.rint((lat+90)*2).astype(int); x=np.rint(lon*np.cos(np.radians(y/2-90))*2).astype(int); name=np.array([f"{a:03d}.{b:03d}" for a,b in zip(x,y)])
A=hp.nside2pixarea(NS,degrees=True); rows=[]
for r in csv.DictReader(open(D/'ledger.csv')):
    T=(D/'units'/f"{r['unit']}.txt").read_text().split(); k=np.isin(name,T); 
    if k.any(): rows.append((f[k].sum()*A,r['unit'],r['rc2'],r['rc2_by'],len(set(name[k])),len(T),np.median(lon[k]),np.median(lat[k])))
rows.sort(reverse=True); tot=0
for r in rows:
    tot+=r[0]; print(f"{r[1]:9s} {r[2]:9s} by {r[3]:8s} {r[0]:6.1f} deg2  tiles {r[4]}/{r[5]}  RA {r[6]:.0f} Dec {r[7]:.0f}  running {tot:.0f}")
