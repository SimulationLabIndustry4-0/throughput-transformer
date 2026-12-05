# Casi di letteratura (Adwan et al.): simulazione, DDX e Transformer (TH_FINAL, default v6c = modello finale).
import json,os,numpy as np
FIN=os.environ.get('TH_FINAL','v6c')
C=json.load(open('results/benchmark_lett/casi.json'))
P=[json.load(open(f'results/benchmark_lett/pred_{FIN}_M_alibi_360k_s{s}_bbs.json')) for s in (0,1)]
print(type(P[0]), (list(P[0].keys())[:8] if isinstance(P[0],dict) else P[0][:1]))
for c in C:
    tb=1+max(np.array(c['p'])/np.array(c['r']))
    print(c['cid'],c['k'],c['N'],c['ref_tipo'],c['ref'],'sim/ciclo %.4f se %.4f ddx %.4f'%(c['th_bbs']/tb,c['th_bbs_sd']/tb/np.sqrt(10),c['th_ddx']/tb), 'max r',max(c['r']))
pr=np.array([[q['pred'][str(i)] for i in range(len(C))] for q in P])
for i,c in enumerate(C):
    tb=1+max(np.array(c['p'])/np.array(c['r']))
    y=c['th_bbs']; ex=c['ref']*tb if i>=3 else np.nan
    print(i+1,'Transformer s0 %+.2f%% s1 %+.2f%% ens %+.2f%% | ddx %+.2f%% (vs sim) | vs esatto: sim %+.2f%% Transformer ens %+.2f%% ddx %+.2f%%'%(
      100*(pr[0,i]/y-1),100*(pr[1,i]/y-1),100*(pr[:,i].mean()/y-1),100*(c['th_ddx']/y-1),100*(y/ex-1),100*(pr[:,i].mean()/ex-1),100*(c['th_ddx']/ex-1)))
