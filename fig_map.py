#!/usr/bin/env python3
import numpy as np, pandas as pd, matplotlib as mpl
mpl.use("Agg"); import matplotlib.pyplot as plt
UP="/sessions/jolly-beautiful-newton/mnt/uploads"; OUT="/sessions/jolly-beautiful-newton/mnt/outputs/repln"; FIG=f"{OUT}/figures"
mpl.rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif"],"font.size":9,
 "axes.titlesize":10,"axes.titleweight":"bold"})
def nlow(s): return s.astype(str).str.strip().str.lower()
# NGA centroids per lga
n=pd.read_csv(f"{UP}/nga_3w_master_geolocated.csv",low_memory=False)
ngc=n.groupby('lga')[['centroid_lat','centroid_lon']].mean().reset_index()
nl=pd.read_csv(f"{OUT}/nga_lga_summary.csv").merge(ngc,on='lga',how='left').dropna(subset=['centroid_lat','fbo_share'])
# DRC centroids per unit
d=pd.read_csv(f"{UP}/drc_3w_master_geolocated.csv",low_memory=False); d=d[nlow(d['organisation'])!='autre'].copy()
d['unit']=d['territoire_official'].fillna(d['territoire'])
dgc=d.groupby('unit')[['geo_lat','geo_lon']].mean().reset_index()
dl=pd.read_csv(f"{OUT}/drc_terr_summary.csv").merge(dgc,on='unit',how='left')
dl=dl[(dl['n_total_raw']>=5)].dropna(subset=['geo_lat','fbo_share'])

fig,(a,b)=plt.subplots(1,2,figsize=(8.2,4.2),gridspec_kw={'width_ratios':[1,1.5]})
fig.subplots_adjust(wspace=0.32)
cmap='viridis'
sc=a.scatter(nl.centroid_lon,nl.centroid_lat,c=nl.fbo_share*100,cmap=cmap,s=55,vmin=0,vmax=60,edgecolor='white',lw=.5)
a.set_title("A  NE Nigeria (LGAs)",fontsize=9.5); a.set_xlabel("Longitude"); a.set_ylabel("Latitude")
a.set_aspect('equal',adjustable='datalim'); a.grid(color='#eeeeee',lw=.5)
sc2=b.scatter(dl.geo_lon,dl.geo_lat,c=dl.fbo_share*100,cmap=cmap,s=40,vmin=0,vmax=60,edgecolor='white',lw=.4)
b.set_title("B  DR Congo (territoires)",fontsize=9.5); b.set_xlabel("Longitude"); b.set_ylabel("Latitude")
b.set_aspect('equal',adjustable='datalim'); b.grid(color='#eeeeee',lw=.5)
cb=fig.colorbar(sc2,ax=[a,b],shrink=.7,pad=.02); cb.set_label("FBO share (%)")
fig.savefig(f"{FIG}/fig5_map.pdf",bbox_inches='tight'); fig.savefig(f"{FIG}/fig5_map.png",dpi=180,bbox_inches='tight')
print("map written; NGA pts",len(nl),"DRC pts",len(dl))
