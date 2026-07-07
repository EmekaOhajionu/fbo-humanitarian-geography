#!/usr/bin/env python3
import numpy as np, pandas as pd, matplotlib as mpl
mpl.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
OUT="/sessions/jolly-beautiful-newton/mnt/outputs/repln"; FIG=f"{OUT}/figures"
import os; os.makedirs(FIG,exist_ok=True)
mpl.rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif"],"font.size":9,
 "axes.spines.top":False,"axes.spines.right":False,"axes.titlesize":10,"axes.titleweight":"bold",
 "axes.labelsize":9,"legend.fontsize":8,"xtick.labelsize":8,"ytick.labelsize":8,
 "axes.grid":True,"grid.color":"#e6e6e6","grid.linewidth":0.6,"figure.dpi":160})
FBO="#0072B2"; NFBO="#E69F00"; PT="#2166ac"; FIT="#b2182b"; GREY="#666666"
def save(fig,name):
    fig.tight_layout(); fig.savefig(f"{FIG}/{name}.pdf"); fig.savefig(f"{FIG}/{name}.png",dpi=180); plt.close(fig)
def fitline(ax,x,y,color=FIT):
    x=np.asarray(x,float);y=np.asarray(y,float)
    m=np.isfinite(x)&np.isfinite(y);x,y=x[m],y[m]
    b,a=np.polyfit(x,y,1);xs=np.linspace(x.min(),x.max(),50)
    ax.plot(xs,a+b*xs,color=color,lw=1.8,zorder=5);return b

nl=pd.read_csv(f"{OUT}/nga_lga_summary.csv"); dl=pd.read_csv(f"{OUT}/drc_terr_summary.csv")
dl=dl[dl['n_total_raw']>=5].copy()
ns=pd.read_csv(f"{OUT}/nga_sector_shares.csv"); ds=pd.read_csv(f"{OUT}/drc_sector_shares.csv")

# ---- F1 distribution ----
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,3.4))
order=['Adamawa','Borno','Yobe']
data=[nl.loc[nl.state==s,'fbo_share'].values*100 for s in order]
bp=a.boxplot(data,labels=[f"{s}\n({int(round(nl.loc[nl.state==s,'muslim_share'].iloc[0]*100))}% Musl.)" for s in order],
   patch_artist=True,widths=0.6,medianprops=dict(color="black"))
for box in bp['boxes']: box.set(facecolor=FBO,alpha=.35)
for i,s in enumerate(order): a.scatter(np.random.normal(i+1,.05,len(data[i])),data[i],s=10,color=FBO,alpha=.7,zorder=3)
a.set_title("A  Nigeria — FBO share by state"); a.set_ylabel("FBO share of classified orgs (%)")
prov=dl.groupby('province_official').filter(lambda x:len(x)>=4)
po=prov.groupby('province_official')['fbo_share'].median().sort_values().index.tolist()
dd=[prov.loc[prov.province_official==p,'fbo_share'].values*100 for p in po]
bp=b.boxplot(dd,labels=po,patch_artist=True,vert=False,widths=0.6,medianprops=dict(color="black"))
for box in bp['boxes']: box.set(facecolor=NFBO,alpha=.35)
b.set_title("B  DRC — FBO share by province"); b.set_xlabel("FBO share of classified orgs (%)")
b.text(.98,.02,"provinces with ≥4 territoires",transform=b.transAxes,ha='right',va='bottom',fontsize=7,color=GREY,style='italic')
save(fig,"fig1_distribution")

# ---- F2 gap-filling ----
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,3.3),sharey=False)
a.scatter(nl.log_total_orgs,nl.fbo_share*100,s=18,color=PT,alpha=.75,edgecolor="white",lw=.4)
sl=fitline(a,nl.log_total_orgs,nl.fbo_share*100); a.set_title("A  Nigeria (H1)")
a.set_xlabel("log total organizations"); a.set_ylabel("FBO share (%)")
a.text(.04,.93,f"slope = {sl:+.1f} pp",transform=a.transAxes,color=FIT,fontsize=8)
b.scatter(dl.log_total_orgs,dl.fbo_share*100,s=18,color=PT,alpha=.75,edgecolor="white",lw=.4)
sl=fitline(b,dl.log_total_orgs,dl.fbo_share*100); b.set_title("B  DRC (H1)")
b.set_xlabel("log total organizations"); b.set_ylabel("FBO share (%)")
b.text(.04,.93,f"slope = {sl:+.1f} pp",transform=b.transAxes,color=FIT,fontsize=8)
save(fig,"fig2_gapfilling")

# ---- F3 sector ----
fig,(a,b)=plt.subplots(1,2,figsize=(7.6,3.8))
def bars(ax,df,scol,title,chi):
    df=df.sort_values('FBO'); y=np.arange(len(df)); h=.38
    ax.barh(y+h/2,df.FBO,h,color=FBO,label="FBO"); ax.barh(y-h/2,df.NFBO,h,color=NFBO,label="Non-FBO")
    ax.set_yticks(y); ax.set_yticklabels(df[scol],fontsize=7.5); ax.set_xlabel("share of orgs in sector (%)")
    ax.set_title(title); ax.grid(axis='y',visible=False); ax.text(.97,.45,chi,transform=ax.transAxes,ha='right',fontsize=7.5,color=GREY)
bars(a,ns,'sector',"A  Nigeria (H2)","$\\chi^2$=89.4, df 8, p<.001")
bars(b,ds,'sec',"B  DRC (H2)","$\\chi^2$=52.2, df 7, p<.001")
a.legend(loc='lower right',frameon=False,bbox_to_anchor=(1.0,0.08))
save(fig,"fig3_sector")

# ---- F4 co-religionist ----
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,3.3))
a.scatter(nl.muslim_share*100,nl.fbo_share*100,s=18,color=PT,alpha=.75,edgecolor="white",lw=.4)
sl=fitline(a,nl.muslim_share*100,nl.fbo_share*100); a.set_title("A  Nigeria (H3)")
a.set_xlabel("Muslim population share (%)"); a.set_ylabel("FBO share (%)")
a.text(.04,.06,f"slope = {sl:+.2f} pp  (p<.001)",transform=a.transAxes,color=FIT,fontsize=8)
man=dl.province_official=="Maniema"
b.scatter(dl.loc[~man,'muslim_share']*100,dl.loc[~man,'fbo_share']*100,s=18,color=PT,alpha=.7,edgecolor="white",lw=.4,label="other provinces")
b.scatter(dl.loc[man,'muslim_share']*100,dl.loc[man,'fbo_share']*100,s=26,color=FIT,alpha=.9,edgecolor="white",lw=.4,label="Maniema",zorder=6)
sl=fitline(b,dl.muslim_share*100,dl.fbo_share*100,color=FIT)
slx=fitline(b,dl.loc[~man,'muslim_share']*100,dl.loc[~man,'fbo_share']*100,color=GREY)
b.set_title("B  DRC (H3)"); b.set_xlabel("Muslim population share (%)"); b.set_ylabel("FBO share (%)")
b.legend(loc='upper right',frameon=False,fontsize=7.5)
b.text(.04,.93,f"all: {sl:+.2f} (p=.02)",transform=b.transAxes,color=FIT,fontsize=7.5)
b.text(.04,.85,f"excl. Maniema: {slx:+.2f} (n.s.)",transform=b.transAxes,color=GREY,fontsize=7.5)
save(fig,"fig4_coreligionist")
print("figures written:",sorted(os.listdir(FIG)))
