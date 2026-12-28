"""Dış merkez sınamasını baştan çalıştırır. Aynı klasörde: evida.py, evida.c, kiyas_protokolu.py, ek_analizler.py, kalp_4_merkez.csv
python dis_merkez_kos.py 1    Cleveland ile eğitim, öteki üç hastanede sınama (617 hasta)
python dis_merkez_kos.py 2    üç hastaneyle eğitim, dışarıda kalanda sınama (dört kez, toplam 920 hasta)
Her rakip iki biçimde kurulur: özgün veri ve eksikli kopyalar eklenmiş veri. Tabloda sınamada iyi çıkan biçim (rakip lehine) yazılır."""
import os, subprocess, sys, types
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
if not os.path.exists('cekirdek/evida.so'):
    os.makedirs('cekirdek', exist_ok=True); subprocess.run(['gcc', '-O3', '-shared', '-fPIC', '-o', 'cekirdek/evida.so', 'evida.c', '-lm'], check=True)
kod = open('evida.py', encoding='utf8').read().replace("os.environ['CS_WORKDIR'] + '/.cache/f'", "os.path.abspath('cekirdek')")
m = types.ModuleType('evida_np'); sys.modules['evida_np'] = m; exec(compile(kod, 'evida.py', 'exec'), m.__dict__)   # dondurulmuş evida.py; yalnız kitaplık yolu değişir
from evida_np import EVIDA
from kiyas_protokolu import ayarla, kayip, rakipler, tahmin
from ek_analizler import GUCLU, kalibrasyon, uclu_kopya
t = pd.read_csv('kalp_4_merkez.csv'); s = [c for c in t if c not in ('merkez', 'target')]
t.loc[t.fluoroscopy_vessels > 3, 'fluoroscopy_vessels'] = np.nan        # geçerli değerler 0-3
al = lambda w: (t.loc[w, s].values.astype(float), t.loc[w, 'target'].values)
bol = [(t.merkez == 'Cleveland', t.merkez != 'Cleveland')] if sys.argv[1:2] != ['2'] else [(t.merkez != h, t.merkez == h) for h in t.merkez.unique()]
R = {**GUCLU, 'Random Forest': rakipler(2)['Random Forest']}; O = {}; Y = []
for egt, snv in bol:
    X, y = al(egt); Xs, ys = al(snv); Y.append(ys); O.setdefault(('EVIDA', ''), []).append(EVIDA().fit(X, y, 2).predict_proba(Xs))
    for ad, (kur, G) in R.items():
        for bicim, (A, b, k) in {'özgün': (X, y, 1), 'kopyalı': (*uclu_kopya(X, y), 3)}.items():
            model, sic, _ = ayarla(kur, G, A, b, k); O.setdefault((ad, bicim), []).append(tahmin(model, sic, Xs))
y = np.concatenate(Y); S = {}
for (ad, bicim), P in O.items():
    P = np.vstack(P); e, c = kalibrasyon(y, P[:, 1]); r = dict(yontem=ad, bicim=bicim, log_kaybi=kayip(P, y), auc=roc_auc_score(y, P[:, 1]), egim=e, sabit=c, ort_risk=P[:, 1].mean())
    if ad not in S or r['log_kaybi'] < S[ad]['log_kaybi']: S[ad] = r
print(len(y), 'hasta, olay oranı', round(y.mean(), 3)); print(pd.DataFrame(S.values()).to_string(index=False, float_format='{:.3f}'.format))
