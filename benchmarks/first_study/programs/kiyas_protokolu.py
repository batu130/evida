"""EVIDA kıyas protokolü: bölme, maskeleme, ayar, kalibrasyon, puanlama ve istatistik tek dosyada.

Çalıştırma : python kiyas_protokolu.py          (scikit-learn içindeki hazır üç veriyle örnek kıyas)
Gerekenler : numpy scipy scikit-learn; rakipler için xgboost lightgbm catboost interpret (yüklü olmayan atlanır)
Veri biçimi: X sayısal dizi, eksik değer NaN; y tam sayı, 0..K-1
M-GAM ve FlagGAM ayrı dosyadadır: yakin_rakipler.py
"""
import time, warnings
from itertools import product
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import wilcoxon
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from evida_np import EVIDA          # derleyici gerektirmeyen sürüm; dondurulmuş C sürümüyle aynı algoritma
warnings.filterwarnings('ignore')


# ---------------------------------------------------------------- 1. DIŞ BÖLME VE MASKELER
def rastgele_maske(sekil, oran, r):
    """True = gözlenen. Tamamı eksik kalan satırda rastgele bir değer açık bırakılır."""
    M = r.random(sekil) >= oran
    bos = ~M.any(1)
    M[bos, r.integers(sekil[1], size=bos.sum())] = True
    return M


def kosullu_maske(X, oran, r):
    """MAR: eksiklik olasılığı, hep gözlenen bir sürücü özelliğin sırasıyla artar."""
    n, p = X.shape
    j = r.integers(p)
    z = np.nan_to_num(X[:, j], nan=np.nanmedian(X[:, j]))
    sira = np.argsort(np.argsort(z + 1e-9 * r.random(n))) / n
    M = r.random((n, p)) >= np.clip(2 * oran * sira, 0, .95)[:, None]
    M[:, j] = True
    return M


def dis_bolme(X, y, bolme):
    """Bütün yöntemler aynı eğitim ve sınama satırlarını, aynı maskeleri görür."""
    e, s = list(StratifiedKFold(5, shuffle=True, random_state=77).split(X, y))[bolme]
    r = np.random.default_rng(bolme + 1)
    ort = lambda A, M: np.where(M, A, np.nan)
    S = {'eksiksiz': X[s]}
    S['mcar3'] = ort(X[s], rastgele_maske(X[s].shape, .3, r))
    S['mcar6'] = ort(X[s], rastgele_maske(X[s].shape, .6, r))
    S['mar3'] = ort(X[s], kosullu_maske(X[s], .3, r))
    uclu = np.vstack([X[e]] + [ort(X[e], rastgele_maske(X[e].shape, q, r)) for q in (.3, .6)])
    return X[e], y[e], uclu, S, y[s]


# ---------------------------------------------------------------- 2. RAKİPLER VE IZGARALAR
class TekSicak(BaseEstimator, TransformerMixin):
    """3-10 düzeyli tam sayı sütunlar göstergelere açılır; düzeyler yalnız eğitim parçasından öğrenilir.
    Bu sütunlarda eksik değer bütün göstergelerde 0 olur, ortanca düzeye gömülmez."""
    def fit(self, X, y=None):
        self.duzey_ = []
        for j in range(X.shape[1]):
            u = np.unique(X[~np.isnan(X[:, j]), j])
            self.duzey_.append(u if 2 < len(u) <= 10 and np.all(u == np.round(u)) else None)
        return self

    def transform(self, X):
        return np.column_stack([X[:, [j]] if u is None else
                                np.where(np.isnan(X[:, [j]]), 0, (X[:, [j]] == u[None]).astype(float)) for j, u in enumerate(self.duzey_)])


medyan = lambda: SimpleImputer(strategy='median', keep_empty_features=True)
dogrusal = lambda m: make_pipeline(TekSicak(), medyan(), StandardScaler(), m)
izgara = lambda **k: [dict(zip(k, v)) for v in product(*k.values())]


def catboost(depth, learning_rate, iterations, K):
    from catboost import CatBoostClassifier
    return CatBoostClassifier(depth=depth, learning_rate=learning_rate, iterations=iterations, verbose=0, thread_count=1, random_seed=0,
                              allow_writing_files=False, loss_function='MultiClass' if K > 2 else 'Logloss')


def rakipler(K):
    R = {
        'Lojistik regresyon': (lambda C: dogrusal(LogisticRegression(C=C, max_iter=400)), izgara(C=[.001, .01, .1, 1, 10, 100])),
        'SVM': (lambda C, gamma: dogrusal(SVC(C=C, gamma=gamma, probability=True, random_state=0, max_iter=100000)), izgara(C=[.1, 1, 10, 100], gamma=['scale', .003, .03])),
        'Karar ağacı': (lambda **k: make_pipeline(medyan(), DecisionTreeClassifier(random_state=0, **k)), izgara(max_depth=[2, 3, 5, 8, None], min_samples_leaf=[3, 10, 25])),
        'Naive Bayes': (lambda v: make_pipeline(medyan(), GaussianNB(var_smoothing=v)), izgara(v=[1e-9, 1e-4, 1e-2, 1e-1])),
        'GAM': (lambda dugum, C: make_pipeline(medyan(), SplineTransformer(n_knots=dugum, degree=3, knots='quantile'), StandardScaler(), LogisticRegression(C=C, max_iter=400)),
                izgara(C=[.001, .01, .1, 1], dugum=[4, 8])),
        'Random Forest': (lambda **k: RandomForestClassifier(300, random_state=0, **k), izgara(max_features=['sqrt', .5], min_samples_leaf=[1, 3, 8])),
        'ExtraTrees': (lambda **k: ExtraTreesClassifier(300, random_state=0, **k), izgara(max_features=['sqrt', .5], min_samples_leaf=[1, 3, 8])),
        'HistGradientBoosting': (lambda **k: HistGradientBoostingClassifier(random_state=0, early_stopping=False, **k), izgara(learning_rate=[.03, .1], max_iter=[60, 200], max_leaf_nodes=[4, 15, 31])),
        'CatBoost': (lambda **k: catboost(K=K, **k), izgara(learning_rate=[.03, .1], depth=[2, 4, 6], iterations=[100, 300])),
    }
    try:
        from xgboost import XGBClassifier
        R['XGBoost'] = (lambda **k: XGBClassifier(n_jobs=1, verbosity=0, tree_method='hist', subsample=.8, colsample_bytree=.8, random_state=0, **k),
                        izgara(learning_rate=[.03, .1], max_depth=[2, 4, 6], n_estimators=[60, 200]))
    except ImportError: pass
    try:
        from lightgbm import LGBMClassifier
        R['LightGBM'] = (lambda **k: LGBMClassifier(n_jobs=1, verbose=-1, random_state=0, subsample=.8, subsample_freq=1, colsample_bytree=.8, **k),
                         izgara(learning_rate=[.03, .1], n_estimators=[60, 200], num_leaves=[4, 15, 31]))
    except ImportError: pass
    return R


# ---------------------------------------------------------------- 3. AYAR SEÇİMİ VE KALİBRASYON
def yumusak(F):
    F = np.exp(F - F.max(1, keepdims=True))
    return F / F.sum(1, keepdims=True)


kirp = lambda P: np.clip(P, 1e-6, 1)                      # log almadan önce her zaman kırpılır; p = 0 eksi sonsuz üretmez
kayip = lambda P, y: float(-np.log(kirp(P[np.arange(len(y)), y])).mean())


def sicaklik(P, y):
    """Tek sayılık kalibrasyon: softmax(t * log p), t iç kat dışı tahminlerde log kaybını en aza indirir."""
    l = np.log(kirp(P))
    return float(np.exp(minimize_scalar(lambda a: kayip(yumusak(l * np.exp(a)), y), bounds=(-2.5, 2.5), method='bounded').x))


def olasilik(model, X, K):
    """Bir iç katın eğitim parçasında hiç örneği olmayan sınıfın sütunu 0 ile doldurulur (110 veride bu durum oluşmadı)."""
    P = np.asarray(model.predict_proba(X))
    if P.shape[1] == K: return P
    O = np.zeros((len(P), K)); O[:, np.asarray(model.classes_).astype(int)] = P
    return O


def ic_katlar(y, kopya):
    """Üç iç kat; bir satırın bütün kopyaları aynı kattadır. olc: seçim ve sıcaklığın öğrenildiği satırlar (kopya = 3 ise yalnız maskeli kopyalar)"""
    n = len(y) // kopya; kat = np.zeros(n, int)
    for i, (_, b) in enumerate(StratifiedKFold(3, shuffle=True, random_state=7).split(np.zeros(n), y[:n])): kat[b] = i
    return np.tile(kat, kopya), np.arange(len(y)) >= (n if kopya > 1 else 0)


def ayarla(kur, G, X, y, kopya=1):
    """Üç iç kat. kopya = 3: X = [eksiksiz, %30 maskeli, %60 maskeli]. Bir satırın üç kopyası aynı katta kalır;
    seçim ve sıcaklık YALNIZ maskeli kopyalardaki kat dışı tahminlerden öğrenilir. Doldurma, tek-sıcak ve standartlaştırma
    model boru hattının içindedir: her iç katta yalnız o katın eğitim parçasında hesaplanır."""
    K = int(y.max()) + 1
    kat, olc = ic_katlar(y, kopya)
    en_iyi = None
    for a in G:
        O = np.zeros((len(y), K))
        for i in range(3): O[kat == i] = olasilik(kur(**a).fit(X[kat != i], y[kat != i]), X[kat == i], K)
        k = kayip(O[olc], y[olc]) if kopya > 1 else np.mean([kayip(O[kat == i], y[kat == i]) for i in range(3)])
        if en_iyi is None or k < en_iyi[0] - 1e-12: en_iyi = (k, a, O)
    k, a, O = en_iyi
    return kur(**a).fit(X, y), sicaklik(O[olc], y[olc]), a


tahmin = lambda model, t, X: yumusak(t * np.log(kirp(model.predict_proba(X))))


def torbalar(y, satir, N):
    """EBM'nin iç doğrulaması satır bazlı: satırların %15'i (sınıf içinde) doğrulamada, bir satırın üç kopyası hep aynı tarafta"""
    u, ilk = np.unique(satir, return_index=True); yu = y[ilk]; B = []
    for s in range(N):
        r = np.random.default_rng(s); val = np.zeros(satir.max() + 1, bool)
        for c in np.unique(yu):
            z = u[yu == c]; k = max(1, int(round(.15 * len(z)))) if len(z) > 1 else 0
            val[r.permutation(z)[:k]] = True
        B.append(np.where(val[satir], -1, 1))
    return np.array(B, dtype=np.int8).T


def ebm(X, y, kopya=1):
    """Etkileşim sayısı (0 ya da 3x) iç katlarda hafif ayarla seçilir. Kat dışı tahminler, sıcaklık ve son model AYNI önerilen
    kapasiteyle kurulur (paketin varsayılanı: 14 torba, öğrenme hızı 0,015). kopya = 3 eksik veri koşuludur."""
    from interpret.glassbox import ExplainableBoostingClassifier as E
    K = int(y.max()) + 1; kat, olc = ic_katlar(y, kopya); satir = np.tile(np.arange(len(y) // kopya), kopya)
    hafif, tam = dict(outer_bags=4, learning_rate=.04, max_rounds=4000), {}

    def kur(it, ayar, m):
        ek = {} if kopya == 1 else dict(bags=torbalar(y[m], satir[m], ayar.get('outer_bags', 14)))
        return E(random_state=0, n_jobs=1, interactions=it, **ayar).fit(X[m], y[m], **ek)

    def kat_disi(it, ayar):
        O = np.full((len(y), K), 1e-6)
        for i in range(3): O[kat == i] = olasilik(kur(it, ayar, kat != i), X[kat == i], K)
        return O

    it = min((0, '3x'), key=lambda v: kayip(kat_disi(v, hafif)[olc], y[olc]))
    O = kat_disi(it, tam)
    return kur(it, tam, np.ones(len(y), bool)), sicaklik(O[olc], y[olc]), dict(interactions=it)


# ---------------------------------------------------------------- 4. PUAN
def puan(P, y):
    K, h = P.shape[1], P.argmax(1)
    v = [k for k in range(K) if 0 < (y == k).sum() < len(y)]
    auc = roc_auc_score(y, P[:, 1]) if K == 2 else np.mean([roc_auc_score(y == k, P[:, k]) for k in v])
    return dict(logloss=kayip(P, y), auc=auc, acc=(h == y).mean(), mcc=matthews_corrcoef(y, h))


# ---------------------------------------------------------------- 5. İSTATİSTİK (veri düzeyinde)
def holm(p):
    p = np.asarray(p, float); sonuc = np.empty(len(p)); en = 0
    for i, j in enumerate(np.argsort(p)):
        en = max(en, min(1, p[j] * (len(p) - i))); sonuc[j] = en
    return sonuc


def karsilastir(evida, rakip):
    """Girdi: veri başına ortalama log kaybı dizileri. Çıktı: EVIDA'nın iyi ve kötü olduğu veri sayısı, iki yönlü Wilcoxon p."""
    d = np.asarray(evida) - np.asarray(rakip)
    return int((d < 0).sum()), int((d > 0).sum()), wilcoxon(d).pvalue


# ---------------------------------------------------------------- ÖRNEK
if __name__ == '__main__':
    from sklearn.datasets import load_breast_cancer, load_iris, load_wine
    for ad, D in (('breast_cancer', load_breast_cancer()), ('wine', load_wine()), ('iris', load_iris())):
        X, y, uclu, S, ys = dis_bolme(D.data.astype(float), D.target, 0)
        K = int(y.max()) + 1
        print(f'\n{ad}: {len(y)} eğitim, {len(ys)} sınama satırı, {X.shape[1]} özellik, {K} sınıf   (log kaybı, küçük olan iyi)')
        print(f"{'':22s}" + ''.join(f'{k:>10s}' for k in S))
        t = time.time(); m = EVIDA().fit(X, y, K)                # EVIDA eksiksiz veriyle bir kez kurulur; ayar ızgarası ve ek kalibrasyon yok
        print(f"{'EVIDA':22s}" + ''.join(f'{kayip(m.predict_proba(Q), ys):10.4f}' for Q in S.values()) + f'   {time.time() - t:.1f} sn')
        for r, (kur, G) in rakipler(K).items():
            t = time.time()
            try:
                m0, t0, _ = ayarla(kur, G, X, y)
                satir = f'{kayip(tahmin(m0, t0, S["eksiksiz"]), ys):10.4f}'
                if r not in ('SVM', 'Karar ağacı', 'Naive Bayes'):   # eksik veri sınamasında bu üçü yok; EBM ayrı işlevdedir: ebm(uclu, np.tile(y, 3), kopya=3)
                    m1, t1, _ = ayarla(kur, G, uclu, np.tile(y, 3), kopya=3)
                    satir += ''.join(f'{kayip(tahmin(m1, t1, S[q]), ys):10.4f}' for q in ('mcar3', 'mcar6', 'mar3'))
                print(f'{r:22s}{satir}   {time.time() - t:.1f} sn')
            except ImportError as hata: print(f'{r:22s} atlandı: {hata}')
