"""sonuclar.csv dosyasından bütün iyi-kötü sayılarını, Wilcoxon ve Holm p değerlerini yeniden hesaplar.
Çalıştırma: python istatistik.py          Gerekenler: numpy pandas scipy
Kural: iki yöntemin ortak dış bölmeleri alınır, veri başına ortalanır, veri düzeyinde iki yönlü Wilcoxon yapılır; Holm aynı tablodaki rakipler arasında.
Eksik veride yalnız ilk dış bölmede çalıştırılan TabPFN 3.5'te Holm, üç koşul x iki ölçüt, altı sınama üzerinden.
EBM için ayrıca C kuralı: bütün bölmeler, üç koşul x iki ölçüt, altı sınama üzerinden Holm; altısı da 110 ve 45 kör veride anlamlıysa EBM rakip listesine katılır."""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
S = pd.read_csv('sonuclar.csv')
HAVUZ = {'110 veri': ['klinik', 'kucuk', 'genel'], '45 kör veri': ['klinik', 'kucuk'], '26 klinik veri': ['klinik'], '65 yarı kör veri': ['genel']}
KOSUL = {'eksiksiz': 'eksiksiz veri', 'mcar3': '%30 rastgele eksik', 'mcar6': '%60 rastgele eksik', 'mar3': '%30 koşullu eksik', 'egt30': 'eğitim ve sınama %30 rastgele eksik'}
OLCUT = {'log_kaybi': 'log kaybı (küçük iyi)', 'auc': 'AUC (büyük iyi)'}
TAM = ['TabPFN 3.5', 'XGBoost', 'CatBoost', 'LightGBM', 'HistGradientBoosting', 'ExtraTrees', 'Random Forest', 'EBM', 'GAM', 'FlagGAM', 'M-GAM', 'Lojistik regresyon', 'SVM', 'Karar ağacı', 'Naive Bayes']
EKSIK = ['XGBoost', 'CatBoost', 'LightGBM', 'HistGradientBoosting', 'ExtraTrees', 'Random Forest', 'EBM', 'GAM', 'FlagGAM', 'M-GAM', 'Lojistik regresyon']
EGITIM = ['XGBoost', 'CatBoost', 'LightGBM', 'Random Forest', 'EBM', 'Lojistik regresyon']
LISTE = lambda k: TAM if k == 'eksiksiz' else EGITIM if k == 'egt30' else EKSIK


def holm(p):
    p = np.asarray(p, float); h = np.empty(len(p)); en = 0
    for i, j in enumerate(np.argsort(p)): en = max(en, min(1, p[j] * (len(p) - i))); h[j] = en
    return h


def kiyasla(kosul, havuz, olcut, r, bolme=None):
    E = S[(S.kosul == kosul) & S.grup.isin(HAVUZ[havuz])]; I = ['grup', 'veri', 'bolme']; yon = -1 if olcut == 'log_kaybi' else 1
    if bolme is not None: E = E[E.bolme == bolme]
    a, b = (E[E.yontem == y].set_index(I)[olcut].dropna() for y in ('EVIDA', r)); i = a.index.intersection(b.index)
    x, z = a[i].groupby(level=[0, 1]).mean(), b[i].groupby(level=[0, 1]).mean(); d = yon * (x - z); d = d.where(d.abs() > 1e-9, 0.0)      # 0,000000001 altı fark eşitlik sayılır
    return r, len(d), len(i), x.mean(), z.mean(), int((d > 1e-12).sum()), int((d < -1e-12).sum()), wilcoxon(d).pvalue


SUTUN = ['rakip', 'veri', 'dış bölme', 'EVIDA', 'rakip ort.', 'EVIDA iyi', 'EVIDA kötü', 'p']


def tablo(kosul, havuz, olcut, rakipler):
    T = pd.DataFrame([kiyasla(kosul, havuz, olcut, r) for r in rakipler], columns=SUTUN); T['Holm p'] = holm(T.p)
    return T.sort_values('rakip ort.', ascending=olcut == 'log_kaybi')


def alti_sinama(havuz, r, bolme):
    T = pd.DataFrame([(KOSUL[k], OLCUT[o]) + kiyasla(k, havuz, o, r, bolme) for k in ('mcar3', 'mcar6', 'mar3') for o in OLCUT], columns=['koşul', 'ölçüt'] + SUTUN); T['Holm p'] = holm(T.p)
    return T


if __name__ == '__main__':
    pd.set_option('display.width', 220); f = {'EVIDA': '{:.4f}'.format, 'rakip ort.': '{:.4f}'.format, 'p': '{:.2g}'.format, 'Holm p': '{:.2g}'.format}
    for k in KOSUL:
        for h in HAVUZ:
            for o in OLCUT: print(f'\n=== {KOSUL[k]} | {h} | {OLCUT[o]}'); print(tablo(k, h, o, LISTE(k)).to_string(index=False, formatters=f))
    print('\n\nALTI SINAMALIK AİLE (üç koşul x iki ölçüt): TabPFN 3.5 yalnız ilk dış bölme; EBM bütün bölmeler (C kuralı)')
    for r, b in (('TabPFN 3.5', 0), ('EBM', None)):
        for h in HAVUZ: print(f'\n=== {r} | {h}'); print(alti_sinama(h, r, b).to_string(index=False, formatters=f))
    print('\n\nDUYARLILIK: rakibin öteki biçimi asıl biçimin yerine konarak aynı tablo')
    for y in sorted(v for v in set(S.yontem) if ' (' in v):
        eski = y.split(' (')[0]
        for k in [k for k in KOSUL if ((S.kosul == k) & (S.yontem == y)).any()]:
            for h in ('110 veri', '45 kör veri'):
                for o in OLCUT: T = tablo(k, h, o, [y if r == eski else r for r in LISTE(k)]); print(f'\n=== {KOSUL[k]} | {h} | {OLCUT[o]} | {y}'); print(T[T.rakip == y].to_string(index=False, formatters=f))
