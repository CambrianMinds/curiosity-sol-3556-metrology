from pathlib import Path
import csv, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from scipy.optimize import least_squares
P=Path(__file__).resolve().parent
F=P/'figures'; D=P/'data'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#26343d','axes.edgecolor':'#68757c','xtick.color':'#26343d','ytick.color':'#26343d','pdf.fonttype':42})
rows=list(csv.DictReader((D/'boundary-coordinates.csv').open()))
groups={g:np.array([[float(r[k]) for k in ('x_px','y_px')] for r in rows if r['family']==g]) for g in 'ABCD'}
colors={'A':'#257783','B':'#b46a28','C':'#354b81','D':'#62686d'}
markers={'A':'o','B':'s','C':'^','D':'x'}
labels={'A':'A  Near arc (35)','B':'B  Far arc (24)','C':'C  Upper boundary (26)','D':'D  Lower transition (26)'}
# This image is a byte-identical archived display crop. Keep it separate from the coordinate plot;
# the crop's exact origin was not recovered from its generating record.
Image.open(F/'native.png').resize((820,730),Image.Resampling.NEAREST).save(F/'native-display.png')
fig,ax=plt.subplots(figsize=(5.6,4.3),layout='constrained')
for g,xy in groups.items():ax.scatter(*xy.T,s=15,marker=markers[g],color=colors[g],label=labels[g],linewidths=.8)
ax.set(xlim=(1023,1088),ylim=(998,940),xlabel='DRXX x / native px',ylabel='DRXX y / native px',aspect='equal');ax.grid(alpha=.16);ax.legend(loc='lower left',fontsize=8,frameon=False)
fig.savefig(F/'coordinate-map.pdf');plt.close(fig)
# Geometric construction, frozen parameters from step9_joint_model.json.
xc,yc,a,b,L,th=[1068.3014502815915,985.9458952707624,19.992536102860335,15.739128268362219,40.862168184378014,0.5290995437651157]
u=np.array([np.cos(th),np.sin(th)]);n=np.array([-u[1],u[0]]);c=np.array([xc,yc]);cr=c-L*u
psi=np.linspace(0,2*np.pi,501)
def ellipse(center,a,b,theta):
 u=np.array([np.cos(theta),np.sin(theta)]);n=np.array([-u[1],u[0]]);return center+np.outer(b*np.cos(psi),u)+np.outer(a*np.sin(psi),n)
fig,ax=plt.subplots(figsize=(6.6,3.85),layout='constrained')
for g,center in [('A',c),('B',cr)]:
 q=ellipse(center,a,b,th);ax.plot(*q.T,'--',color='#777d82',lw=1);ax.scatter(*groups[g].T,s=17,marker=markers[g],color=colors[g],label=labels[g],zorder=3)
ax.scatter(*groups['C'].T,s=20,marker='^',color=colors['C'],label=labels['C'],zorder=3)
endpoints=np.array([cr-a*n,c-a*n]);ax.plot(*endpoints.T,'-',color='#4b5158',lw=1.1,label='Common tangent');ax.plot(*np.array([cr,c]).T,':',color='#4b5158',lw=1.1,label='Centre displacement');ax.scatter(*np.array([cr,c]).T,color='#555555',marker='+',s=40)
ax.set(xlim=(1013,1095),ylim=(1009,932),aspect='equal',xlabel='DRXX x / native px',ylabel='DRXX y / native px');ax.grid(alpha=.14);ax.legend(loc='upper right',frameon=False,fontsize=7.4)
fig.savefig(F/'joint-geometry.pdf');plt.close(fig)
# Exact residuals in the publication's six-anchor test (rounded only for CSV export).
sparseidx=[1,2,3,5,6,7,9,10,11,13,14,15,17,18,19,21,22,23]
sparse=[-.098193834,.029317081,.102450058,.281337204,.274642782,.253362741,.055911776,-.045295025,-.181173406,-.320198705,-.244167278,-.079173577,-.161578020,-.221682268,-.266387384,.112595359,-.147925377,-.393824120]
block={
'A':[[-.51597531,-.89407059,-.834335,-.68970766,-.52964641,-.33420652,-.20151214],[.46303192,.31722335,.24483938,.44778793,.53045541,.44529348,.43670374],[.26655455,.03720674,.24424675,-.01361344,.10012149,-.14022651,.0745135],[-.39744409,-.52221209,-.39494845,-.36385528,-.37159269,-.58333587,-.7833343],[-.13367364,.13864582,.53285645,1.12828265,1.96136977,2.4022296,2.81460064]],
'B':[[-1.29110603,-1.07957561,-.8593939,-.69421451,-.42431551],[-.01966429,.03751216,.07836827,.08557716,.00502086],[.01235368,-.0602677,-.1178076,-.07828977,.05917804],[.45679554,.5143902,.52265469,.54165395,.58181163],[.85717985,.97785619,.81870395,.68541813]],
'C':[[1.15963881,.17764553,.99776961,.6801669,.40453073,.46247449],[.49062739,.76157072,.60317687,.3854224,.49727628],[.29360438,.40490371,.41932816,.24157024,.19617417],[.24592963,.07324366,.50157473,.30765269,.19730298],[-.37197045,-.66194826,-1.16610798,-1.29035301,-1.2601707]]}
rearblock=[[-.32302891,-.19615281,-.05219138,.03726906,.24500803],[.42578236,.42093751,.40132297,.34855856,.20679133],[-.05657157,-.18219573,-.29112443,-.30170546,-.21568726],[.01023266,.00946989,-.04254563,-.08720181,-.11553897],[.3141965,.34462277,.10202834,-.12504587]]
with (D/'prediction-residuals.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['protocol','family','index','fold_1_based','residual_px']);w.writerows(('six-anchor','B',i,'',r) for i,r in zip(sparseidx,sparse))
 for g,folds in [*block.items(),('B-rear-only',rearblock)]:
  i=0
  for j,rr in enumerate(folds,1):
   for r in rr:w.writerow(['guarded-rear' if g=='B-rear-only' else 'guarded-joint',g[0],i,j,r]);i+=1
# Rear transfer: use frozen front ellipse and registered centre, not joint model parameters.
fa,fb,ft=20.028974631548266,16.845771691069974,np.deg2rad(28.894753769459456)
ctr=np.array([1036.66472079494,964.8077914992765]);q=ellipse(ctr,fa,fb,ft)
fig,axs=plt.subplots(1,2,figsize=(7,3.35),layout='constrained',gridspec_kw={'width_ratios':[1.05,1.35]})
ax=axs[0];xy=groups['B'];anchors=[0,4,8,12,16,20];ax.plot(*q.T,color='#666',lw=1);ax.scatter(*xy[sparseidx].T,s=22,facecolors='white',edgecolors=colors['B'],linewidths=1.2,label='Withheld (18)',zorder=3);ax.scatter(*xy[anchors].T,s=42,marker='*',c=colors['C'],label='Anchors (6)',zorder=4);ax.set(xlim=(1026,1041),ylim=(952,944),aspect='equal',xlabel='x / native px',ylabel='y / native px');ax.legend(loc='lower right',fontsize=7,frameon=False);ax.grid(alpha=.15)
ax=axs[1];ax.axhline(0,c='#666',lw=.8);ax.vlines(sparseidx,0,sparse,color=colors['B'],lw=1.25);ax.scatter(sparseidx,sparse,color=colors['B'],s=13);ax.set(xlim=(-.5,23.5),ylim=(-.47,.47),xlabel='Far-arc station index',ylabel='Signed residual / px',xticks=[0,4,8,12,16,20,23]);ax.grid(axis='y',alpha=.2)
fig.savefig(F/'rear-transfer.pdf');plt.close(fig)
# Shadow profile measured in separate DRCL crop coordinate system.
shadow=[57,58,58,59,59,59,59,59,59,59,59,59,59,59,59,59,59,58,58,58,58,58,57,57,57,57,56,56,56,55,54,54,53,53,52,51,50,49]
with (D/'shadow-profile-85dn.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['x_drcl_sub120_px','y_bottommost_px','in_fixed_36_columns']);w.writerows((i,y,int(i<=77)) for i,y in enumerate(shadow,42))
fig,ax=plt.subplots(figsize=(6.6,2.15),layout='constrained');x=np.arange(42,80);ax.plot(x,shadow,'o-',ms=3,lw=1,color='#354b81');ax.plot(x[36:],shadow[36:],'o',ms=5,mfc='white',mec='#354b81');ax.invert_yaxis();ax.set(xlabel='DRCL sub120 x / px',ylabel='Bottommost y / px',xticks=[42,48,54,60,66,72,77,79]);ax.grid(alpha=.2);fig.savefig(F/'shadow-profile.pdf');plt.close(fig)
# Regenerate report coordinate tables. Numbers are rounded for print, not for calculations.
for g in 'ABCD':
 rs=[r for r in rows if r['family']==g];out=[]
 for r in rs:
  out.append(f"{r['index']} & {float(r['ray_angle_deg_or_station']):.0f} & {float(r['x_px']):.3f} & {float(r['y_px']):.3f} & {float(r['localization_sigma_px']):.3f} & {float(r['edge_width_sigma_px']):.3f} & {float(r['contrast_radiance']):.4f} \\\\")
 (D/f'table-{g}.tex').write_text('\\begin{tabular}{@{}rrrrrrr@{}}\\tablehead\n'+'\n'.join(out)+'\n\\bottomrule\\end{tabular}\n')
# Local verification on supplied coordinate and residual exports.
rms=lambda x:np.sqrt(np.mean(np.array(x)**2));
for g in 'CD':
 xy=groups[g];_,_,v=np.linalg.svd(xy-xy.mean(axis=0),full_matrices=False);res=(xy-xy.mean(axis=0))@v[-1];print(g,'line RMS',rms(res));assert abs(rms(res)-({'C':.242236387,'D':.187256019}[g]))<1e-6
print('sparse',rms(sparse),'joint heldout',rms([v for folds in block.values() for f in folds for v in f]),'rear heldout',rms(sum(rearblock,[])))
assert abs(rms(sparse)-.2084405296)<1e-7
assert abs(rms([v for folds in block.values() for f in folds for v in f])-.7232999716)<1e-7
assert abs(rms(sum(rearblock,[]))-.2428944402)<1e-7
def signed_ellipse_distance(xy, center, a, b, th):
    uhat=np.array([np.cos(th),np.sin(th)]);nhat=np.array([-uhat[1],uhat[0]])
    uv=(xy-center)@np.stack([uhat,nhat],axis=1);u,v=uv.T
    t=np.arctan2(v/a,u/b)
    for _ in range(8):
        cp,sp=np.cos(t),np.sin(t);du=b*cp-u;dv=a*sp-v
        f1=-b*sp*du+a*cp*dv
        f2=-b*cp*du+b*b*sp*sp-a*sp*dv+a*a*cp*cp
        t-=np.clip(f1/(np.maximum(np.abs(f2),1e-10)*np.where(f2>=0,1,-1)),-.5,.5)
    return np.hypot(u-b*np.cos(t),v-a*np.sin(t))*np.where((u/b)**2+(v/a)**2>=1,1,-1)
joint=np.concatenate([signed_ellipse_distance(groups['A'],c,a,b,th),signed_ellipse_distance(groups['B'],cr,a,b,th),(groups['C']-c)@n+a])
print('joint fit',rms(joint));assert abs(rms(joint)-.37882928820435463)<1e-6
print('six-anchor geometry',rms(signed_ellipse_distance(groups['B'][sparseidx],ctr,fa,fb,ft)));assert abs(rms(signed_ellipse_distance(groups['B'][sparseidx],ctr,fa,fb,ft))-.2084405296075429)<1e-6
