import csv, numpy as np, soundfile as sf, collections, sys
sys.path.insert(0,__import__('os').path.dirname(__file__))
from build_mixtures import active_mask, active_rms
rows=list(csv.DictReader(open('data/metadata.csv')))
errs=[]; tir_err=[]; peaks=[]; durs=set(); sumerr=[]
for r in rows:
    d=f"data/mixtures/{r['mix_id']}"
    m,sr=sf.read(d+'/mix.wav'); t,_=sf.read(d+'/gt1.wav'); i,_=sf.read(d+'/gt2.wav')
    durs.add((len(m),len(t),len(i),sr))
    peaks.append(np.abs(m).max())
    sumerr.append(np.abs(m-(t+i)).max())
    _,st=active_mask(t,sr,35); _,si=active_mask(i,sr,35)
    tir=20*np.log10(active_rms(t,st)/active_rms(i,si)); tir_err.append(tir-float(r['tir_db']))
    if np.abs(t).max()>=0.999 or np.abs(i).max()>=0.999: errs.append(r['mix_id'])
print('files:',len(rows),'| shapes:',durs)
print('max |mix-(gt1+gt2)|: %.2e (16-bit LSB=3.05e-05)'%max(sumerr))
print('mix peak range: %.3f-%.3f'%(min(peaks),max(peaks)), '| clipping in gt:',errs)
print('achieved TIR minus target (dB): mean %.3f, max abs %.3f'%(np.mean(tir_err),np.max(np.abs(tir_err))))
print('TIR counts:',collections.Counter(r['tir_db'] for r in rows))
print('fold counts:',collections.Counter(r['fold'] for r in rows))
tc=collections.Counter(r['target_class'] for r in rows); print('target classes:',dict(tc))
ic=collections.Counter(r['interferer_class'] for r in rows); print('interferer classes:',dict(ic))
print('same-class pairs:',sum(r['target_class']==r['interferer_class'] for r in rows))
clips=[r['target_clip'] for r in rows]+[r['interferer_clip'] for r in rows]
print('clips used:',len(clips),'unique:',len(set(clips)))
src=collections.defaultdict(set)
for r in rows:
    for c in (r['target_clip'],r['interferer_clip']): src[c.split('-')[1]].add(r['fold'])
print('source recordings spanning >1 fold:',sum(len(v)>1 for v in src.values()))
ov=np.array([float(r['overlap_ratio']) for r in rows])
print('overlap ratio: min %.2f median %.2f | <0.2: %d mixtures'%(ov.min(),np.median(ov),(ov<0.2).sum()))
print([ (r['mix_id'],r['overlap_ratio']) for r in rows if float(r['overlap_ratio'])<0.2])
