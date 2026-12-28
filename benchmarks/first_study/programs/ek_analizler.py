"""25 Aralık 2026 ek analizleri: güçlü doldurma, eğitim verisi de eksik, dengesizlik ölçüleri, dış merkez doğrulaması.
Bölme, maske, ayar seçimi, kalibrasyon ve puan kiyas_protokolu.py dosyasındaki işlevlerdir; burada yalnız yeni parçalar vardır.
scikit-learn 1.6 ya da üstü gerekir (sonuçlar 1.9.1 ile üretildi).

Çalıştırma : python ek_analizler.py                      (scikit-learn içindeki iki veriyle örnek)
             python ek_analizler.py kalp <klasör>        (dış merkez; klasörde PMLB'nin heart_disease_*.tsv.gz dosyaları)
"""
import sys, warnings
import numpy as np, pandas as pd, sklearn
if tuple(int(q) for q in sklearn.__version__.split('.')[:2]) < (1, 6):      # eski sürümde IterativeImputer, keep_empty_features=True ile yinelemeyi atlar ve ortancayı geri verir (düzeltme: 1.6.0, #29779)
    raise ImportError(f'scikit-learn 1.6 ya da üstü gerekir, kurulu sürüm {sklearn.__version__}')
from scipy.optimize import minimize
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import SplineTransformer, StandardScaler
from evida_np import EVIDA
from kiyas_protokolu import ayarla, dis_bolme, izgara, kayip, kirp, olasilik, rakipler, rastgele_maske, sicaklik, tahmin, yumusak
warnings.filterwarnings('ignore')


# ---------------------------------------------------------------- 1. GÜÇLÜ DOLDURMA (lojistik regresyon ve GAM)
class GucluDoldurma:
    """Yinelemeli regresyonla doldurma (MICE benzeri, 10 tur, BayesianRidge) ve eksiklik göstergesi. Yalnız eğitim parçasında öğrenilir.
    Doldurulan değer eğitimdeki en küçük ve en büyük değerin dışına çıkmaz; 3-10 düzeyli tam sayı sütunlar en yakın düzeye yuvarlanır.
    Eğitim parçasında hiç eksik yoksa sınamadaki eksikler ortancayla doldurulur; eksikli kopyalarla ve eksik eğitim verisiyle yapılan koşularda bu yola girilmez."""
    def fit(self, X):
        S = [X[~np.isnan(X[:, j]), j] for j in range(X.shape[1])]
        self.gosterge = np.isnan(X).any(0)
        self.duzey = [u if 2 < len(u) <= 10 and np.all(u == np.round(u)) else None for u in map(np.unique, S)]
        if self.gosterge.any():
            alt = np.array([s.min() if len(s) else 0. for s in S]); ust = np.array([s.max() if len(s) else 1. for s in S]); ust = np.where(ust <= alt, alt + 1e-6, ust)
            self.d = IterativeImputer(max_iter=10, random_state=0, initial_strategy='median', keep_empty_features=True, min_value=alt, max_value=ust, skip_complete=False).fit(X)
        else: self.d, self.ortanca = None, np.nan_to_num(np.nanmedian(X, 0))
        return self

    def transform(self, X):
        N = np.isnan(X); Z = self.d.transform(X) if self.d is not None else np.where(N, self.ortanca, X)
        for j, u in enumerate(self.duzey):
            if u is not None and N[:, j].any(): Z[N[:, j], j] = u[np.abs(Z[N[:, j], j][:, None] - u[None]).argmin(1)]
        return Z, N[:, self.gosterge].astype(float)


class Dogrusal:
    """tur = 'LR': düzeyli sütunlar tek-sıcak; tur = 'GAM': her sütun üçüncü derece spline. Ardından standartlaştırma ve L2 cezalı lojistik regresyon."""
    _bellek = {}                      # aynı eğitim parçasında doldurma bir kez öğrenilir (yalnız hız için)

    def __init__(self, tur, C, dugum=None): self.tur, self.C, self.dugum = tur, C, dugum

    def _doldur(self, X):
        a = (X.shape, hash(X.tobytes()))
        if a not in self._bellek:
            if len(self._bellek) > 8: self._bellek.clear()
            self._bellek[a] = GucluDoldurma().fit(X)
        return self._bellek[a]

    def _tasarim(self, X, ogren=False):
        Z, I = self.dol.transform(X)
        if self.tur == 'LR': return np.column_stack([Z[:, [j]] if u is None else (Z[:, [j]] == u[None]).astype(float) for j, u in enumerate(self.dol.duzey)] + [I])
        if ogren: self.sp = SplineTransformer(n_knots=self.dugum, degree=3, knots='quantile').fit(Z)
        return np.hstack([self.sp.transform(Z), I])

    def fit(self, X, y):
        self.dol = self._doldur(X); A = self._tasarim(X, True); self.sc = StandardScaler().fit(A)
        self.m = LogisticRegression(C=self.C, max_iter=400).fit(self.sc.transform(A), y); self.classes_ = self.m.classes_
        return self

    def predict_proba(self, X): return self.m.predict_proba(self.sc.transform(self._tasarim(X)))


GUCLU = {'Lojistik regresyon (güçlü doldurma)': (lambda C: Dogrusal('LR', C), izgara(C=[.001, .01, .1, 1, 10, 100])),
         'GAM (güçlü doldurma)': (lambda dugum, C: Dogrusal('GAM', C, dugum), izgara(dugum=[4, 8], C=[.001, .01, .1, 1]))}


# ---------------------------------------------------------------- 2. EĞİTİM VERİSİ DE EKSİK
def egitim_de_eksik(uclu, y):
    """Eğitim verisi olarak yalnız %30 maskeli kopya kullanılır. EVIDA dahil her yöntem yalnız bu veriyi görür; ayar kopya = 1 düzeniyle seçilir."""
    n = len(y); return uclu[n:2 * n], y


# ---------------------------------------------------------------- 3. DENGESİZLİK ÖLÇÜLERİ (yeni model kurulmaz, kayıtlı tahminlerden)
def denge_puani(P, y):
    """AUPRC: iki sınıfta az görülen sınıf, çok sınıfta sınıf ortalaması. Dengeli duyarlık: sınıf başına doğru bulma oranlarının ortalaması (en olası sınıf seçilerek; eşik ayarı ve sınıf sıklığına göre düzeltme yok)."""
    K = P.shape[1]; sayi = np.bincount(y, minlength=K); v = [k for k in range(K) if 0 < sayi[k] < len(y)]; h = P.argmax(1)
    if K == 2: k = int(sayi[1] <= sayi[0]); ap = average_precision_score(y == k, P[:, k])
    else: ap = np.mean([average_precision_score(y == k, P[:, k]) for k in v])
    return dict(auprc=ap, mcc=matthews_corrcoef(y, h), dengeli_duyarlik=np.mean([(h[y == k] == k).mean() for k in range(K) if sayi[k]]))


# ---------------------------------------------------------------- 4. DIŞ MERKEZ
def kalibrasyon(y, p):
    """eğim: logit(p) üzerine lojistik regresyonun eğimi; sabit: eğim 1 iken kesişim. İdeal 1 ve 0."""
    l = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))); f = lambda a, b: np.mean(np.logaddexp(0, a + b * l) - y * (a + b * l))
    return minimize(lambda v: f(v[0], v[1]), [0., 1.], method='BFGS').x[1], minimize(lambda v: f(v[0], 1.), [0.], method='BFGS').x[0]


def kalp_oku(klasor):
    D = {}
    for ad, d in (('Cleveland', 'cleveland'), ('Budapeşte', 'hungarian'), ('Long Beach', 'va_long_beach'), ('Zürih', 'zurich')):
        t = pd.read_csv(f'{klasor}/heart_disease_{d}.tsv.gz', sep='\t')
        if 'serum_cholesterol' not in t: t.insert(4, 'serum_cholesterol', np.nan)                 # Zürih'te kolesterol hiç ölçülmemiş
        t.loc[t.fluoroscopy_vessels > 3, 'fluoroscopy_vessels'] = np.nan                           # geçerli değerler 0-3; 9 kodu eksik sayıldı
        D[ad] = t
    s = [c for c in D['Cleveland'] if c != 'target']
    return {a: (t[s].astype(float).values, t.target.values.astype(int)) for a, t in D.items()}


def uclu_kopya(X, y):
    """Dış merkezde eksik değer olduğu için rakiplere eksikli kopyalar da verilir (asıl kıyasla aynı düzen, tohum 1)."""
    r = np.random.default_rng(1); m = lambda q: np.where(rastgele_maske(X.shape, q, r), X, np.nan)
    return np.vstack([X, m(.3), m(.6)]), np.tile(y, 3)


def tablo_yaz(baslik, S):
    print('\n' + baslik); print(pd.DataFrame(S).to_string(index=False, float_format='{:.3f}'.format))


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == 'kalp':
        D = kalp_oku(sys.argv[2]); X, y = D['Cleveland']; yer = [m for m in D if m != 'Cleveland']; Xs = np.vstack([D[m][0] for m in yer]); ys = np.concatenate([D[m][1] for m in yer]); S = []
        def ekle(ad, P): p = P[:, 1]; e, s = kalibrasyon(ys, p); S.append(dict(yontem=ad, log_kaybi=kayip(P, ys), auc=roc_auc_score(ys, p), egim=e, sabit=s, ort_risk=p.mean()))
        ekle('EVIDA', EVIDA().fit(X, y, 2).predict_proba(Xs)); X3, y3 = uclu_kopya(X, y)
        for ad, (kur, G) in {**GUCLU, **{a: g for a, g in rakipler(2).items() if a in ('XGBoost', 'LightGBM', 'CatBoost', 'HistGradientBoosting', 'Random Forest', 'ExtraTrees')}}.items(): m, t, _ = ayarla(kur, G, X3, y3, 3); ekle(ad, tahmin(m, t, Xs))
        tablo_yaz(f'Cleveland ({len(y)} hasta) ile eğitim, {" + ".join(yer)} ({len(ys)} hasta) ile sınama', S)
    else:
        from sklearn.datasets import load_breast_cancer, load_wine
        for ad, D in (('breast_cancer', load_breast_cancer()), ('wine', load_wine())):
            X, y, uclu, T, ys = dis_bolme(D.data.astype(float), D.target, 0); K = int(y.max()) + 1; S = []
            for r, (kur, G) in GUCLU.items(): m, t, _ = ayarla(kur, G, uclu, np.tile(y, 3), 3); S.append(dict(yontem=r, **{q: kayip(tahmin(m, t, T[q]), ys) for q in ('mcar3', 'mcar6', 'mar3')}))
            m = EVIDA().fit(X, y, K); S.append(dict(yontem='EVIDA', **{q: kayip(m.predict_proba(T[q]), ys) for q in ('mcar3', 'mcar6', 'mar3')})); tablo_yaz(ad + ': yeni hastada eksik (log kaybı)', S)
            Xe, ye = egitim_de_eksik(uclu, y); S = [dict(yontem='EVIDA', log_kaybi=kayip(EVIDA().fit(Xe, ye, K).predict_proba(T['mcar3']), ys))]
            for r in ('Lojistik regresyon (güçlü doldurma)', 'Random Forest'): kur, G = {**GUCLU, **rakipler(K)}[r]; m, t, _ = ayarla(kur, G, Xe, ye); S.append(dict(yontem=r, log_kaybi=kayip(tahmin(m, t, T['mcar3']), ys)))
            tablo_yaz(ad + ': eğitim ve sınama %30 eksik', S)
