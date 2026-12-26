#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot legacy 2023 reconstruction against the preserved original CSV."""
import argparse, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap=argparse.ArgumentParser()
ap.add_argument('--reference', default=r'C:\Users\董\OneDrive\Desktop\科研\MathSim\data-mean\processed_data_mean.csv')
ap.add_argument('--reconstructed', default='data/legacy/2023/processed_data_mean.csv')
ap.add_argument('--out', default='data/legacy/2023/reverse_compare.png')
args=ap.parse_args()
old=pd.read_csv(args.reference); new=pd.read_csv(args.reconstructed)
old['time']=pd.to_datetime(old['time']); new['time']=pd.to_datetime(new['time'])
m=old.merge(new,on=['time','segment_id'],suffixes=('_old','_new'))
fig,axes=plt.subplots(2,2,figsize=(10,9),dpi=160)
for ax,var,unit in zip(axes.ravel(),['so','thetao','uo','vo'],['PSU','degC','m/s','m/s']):
 x=m[var+'_old'].to_numpy(float); y=m[var+'_new'].to_numpy(float)
 e=y-x; rmse=float(np.sqrt(np.mean(e*e))); r2=float(1-np.sum(e*e)/np.sum((x-x.mean())**2))
 ax.scatter(x,y,s=4,alpha=.25,linewidths=0)
 lo=min(x.min(),y.min()); hi=max(x.max(),y.max()); ax.plot([lo,hi],[lo,hi],'r--',lw=1)
 ax.set_xlabel('legacy old '+var+' ('+unit+')'); ax.set_ylabel('reconstructed '+var+' ('+unit+')')
 ax.set_title(var+'  RMSE=%.4g  R2=%.4f'%(rmse,r2)); ax.grid(alpha=.25)
plt.tight_layout()
os.makedirs(os.path.dirname(args.out),exist_ok=True)
fig.savefig(args.out,bbox_inches='tight')
print('saved',args.out)
