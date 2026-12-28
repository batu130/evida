"""En yakın iki açıklanabilir rakip, EVIDA kıyasındaki kullanımıyla.
M-GAM  : özgün çözücü (fastsparsegams 0.1.2) ve özgün ikileştirme kuralı (eşikler, eksiklik göstergeleri, eksiklik x eşik etkileşimleri)
FlagGAM: arXiv 2605.31189v2 tarifinden yeniden yazıldı (yazarların kodu kullanılmadı); bayrak seçimi BH düzeltmeli, son katman lojistik regresyon
İkisi de eksik veride EVIDA dışındaki diğer rakiplerle aynı üçlü eğitim verisini görür: [eksiksiz, %30 maskeli, %60 maskeli].
"""
import numpy as np, pandas as pd
import fastsparsegams as fs
from scipy.optimize import minimize_scalar
from scipy.stats import chi2_contingency, norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
ESIK = np.linspace(0, 1, 10)[1:-1]
LAMBDA = [20, 10, 5, 2, 1, .5, .4, .2, .1, .05, .02, .01, .005]        # 13 ceza düzeyi; üçlü veride 3 katı (kayıp satır toplamı olduğu için)
kirp = lambda P: np.clip(P, 1e-6, 1)
kayip = lambda P, y: -np.log(kirp(P[np.arange(len(y)), y])).mean()
ikili_kayip = lambda p, y: -np.log(kirp(np.where(y == 1, p, 1 - p))).mean()


def yumusak(s):
    P = np.exp(s - s.max(-1, keepdims=True)); return P / P.sum(-1, keepdims=True)


def sicaklik(P, y):
    l = np.log(kirp(P)); return float(np.exp(minimize_scalar(lambda a: kayip(yumusak(l * np.exp(a)), y), bounds=(-2.5, 2.5), method='bounded').x))


def ic_katlar(y, kopya, kat):
    """Bir satırın bütün kopyaları aynı tarafta; üçlü veride doğrulama yalnız maskeli kopyalarda"""
    n = len(y) // kopya
    for i, j in StratifiedKFold(kat, shuffle=True, random_state=0).split(np.zeros(n), y[:n]):
        yield (i, j) if kopya == 1 else (np.r_[i, i + n, i + 2 * n], np.r_[j + n, j + 2 * n])


# ------------------------------------------------------------ M-GAM (iki sınıf)
def ikilestir(Xa, Xb):
    p = Xa.shape[1]; A, B = [], []; na, nb = np.isnan(Xa), np.isnan(Xb); eksikli = [j for j in range(p) if na[:, j].any()]      # yalnız eğitim verisine bakar
    for j in eksikli: A.append(na[:, j]); B.append(nb[:, j])
    th = [(j, v) for j in range(p) for v in pd.Series(Xa[:, j]).quantile(ESIK).unique() if not np.isnan(v)]
    with np.errstate(invalid='ignore'): Ta = [Xa[:, j] <= v for j, v in th]; Tb = [Xb[:, j] <= v for j, v in th]
    A += Ta; B += Tb
    for o in eksikli:
        for (j, v), a, b in zip(th, Ta, Tb):
            if j == o: continue
            x, y = na[:, o] & a, nb[:, o] & b
            if x.any(): A.append(x); B.append(y)             # yalnız eğitim verisine bakar
    return np.array(A, float).T, np.array(B, float).T


def coz(A, y, ceza):
    return fs.fit(A, (y * 2 - 1).astype(int), loss='Exponential', max_support_size=100, algorithm='CDPSI', lambda_grid=[list(ceza)], num_lambda=None, num_gamma=None)


def olasilik(m, B):
    F = B @ np.asarray(m.coeffs[0].todense()) + np.asarray(m.intercepts[0]).ravel(); return 1 / (1 + np.exp(-2 * np.clip(F, -30, 30)))


def mgam(X, y, XB, kopya=1):
    """Ceza iç katlarda log kaybıyla (eksiksizde 5, üçlüde 3 kat), ardından tek sıcaklık. Yol seyrekten yoğuna ilerler; en iyi ceza yolun ucundaysa yol uzatılır."""
    ceza = [kopya * l for l in LAMBDA]; n = len(y) // kopya; olc = np.arange(len(y)) >= (n if kopya > 1 else 0)
    F = [(i, j) + ikilestir(X[i], X[j]) for i, j in ic_katlar(y, kopya, 3 if kopya > 1 else 5)]; son = 6
    while True:
        O = np.full((len(y), son), np.nan)
        for i, j, A, B in F: p = olasilik(coz(A, y[i], ceza[:son]), B); O[j, :p.shape[1]] = p
        L = np.array([ikili_kayip(O[olc, t], y[olc]) if np.isfinite(O[olc, t]).all() else np.inf for t in range(son)]); g = int(L.argmin())
        if g < son - 1 or son == len(ceza): break
        son = min(len(ceza), son + 2)
    p = O[olc, g]; t = sicaklik(np.c_[1 - p, p], y[olc]); A, B = ikilestir(X, XB); p = olasilik(coz(A, y, ceza[:g + 1]), B)[:, -1]
    return yumusak(t * np.log(kirp(np.c_[1 - p, p])))


# ------------------------------------------------------------ FlagGAM
def kesimler(x, y, K):
    """Bir değişkenin bayrakları: en çok 10 düzeyde eşitlik, yoksa alt ve üst kantil eşikleri; en az max(20, %2) destek, BH q <= 0,05"""
    o = ~np.isnan(x); v, t = x[o], y[o]; n = len(v); destek = min(200, max(20, int(np.ceil(.02 * len(x))))); u = np.unique(v)
    if len(u) < 2: return []
    C = [('=', c) for c in u] if len(u) <= 10 else [('<', c) for c in np.unique(np.quantile(v, np.arange(.05, .46, .05)))] + [('>', c) for c in np.unique(np.quantile(v, np.arange(.55, .96, .05)))]
    R = []
    for s, c in C:
        f = v == c if s == '=' else v <= c if s == '<' else v >= c; a = f.sum()
        if a < destek or n - a < destek: continue
        if K == 2:
            p1, p0 = t[f].mean(), t[~f].mean(); pp = t.mean(); se = np.sqrt(pp * (1 - pp) * (1 / a + 1 / (n - a))); pv = 2 * norm.sf(abs(p1 - p0) / se) if se > 0 else 1; e = abs(p1 - p0)
        else:
            T = np.array([np.bincount(t[f], minlength=K), np.bincount(t[~f], minlength=K)]); T = T[:, T.sum(0) > 0]; c2, pv, _, _ = chi2_contingency(T); e = np.sqrt(c2 / n)
        R.append((s, c, pv, e))
    if not R: return []
    pv = np.array([z[2] for z in R]); od = np.argsort(pv); q = np.empty(len(pv)); q[od] = np.minimum.accumulate((pv[od] * len(pv) / np.arange(1, len(pv) + 1))[::-1])[::-1]; R = [z for z, w in zip(R, q) if w <= .05]
    if len(u) <= 10: return [(s, c) for s, c, _, _ in R]
    return [max((z for z in R if z[0] == s), key=lambda z: z[3])[:2] for s in '<>' if any(z[0] == s for z in R)]


def bayrak_bul(X, y, K):
    F = [(j, s, c) for j in range(X.shape[1]) for s, c in kesimler(X[:, j], y, K)]
    for j in range(X.shape[1]):
        e = np.isnan(X[:, j])
        if e.any() and kesimler(e.astype(float), y, K): F.append((j, '?', 0))       # eksikliğin kendisi bilgi taşıyorsa gösterge
    return F


def bayrakla(X, F):
    with np.errstate(invalid='ignore'): S = [X[:, j] == c if s == '=' else X[:, j] <= c if s == '<' else X[:, j] >= c if s == '>' else np.isnan(X[:, j]) for j, s, c in F]
    return np.array(S, float).T if S else np.zeros((len(X), 1))


def flaggam(X, y, XB, K, kopya=1):
    """Bayraklar her iç katta yeniden seçilir (sızıntı yok); C dört noktadan log kaybıyla, ardından tek sıcaklık"""
    G = [.01, .1, 1, 10]; O = np.full((4, len(y), K), 1 / K); n = len(y) // kopya; olc = np.arange(len(y)) >= (n if kopya > 1 else 0)
    kur = lambda c, A, z: LogisticRegression(C=c, max_iter=2000).fit(A, z)

    def olas(m, B):                                          # iç katta hiç örneği olmayan sınıfın sütunu 0 kalır
        P = np.zeros((len(B), K)); P[:, m.classes_.astype(int)] = m.predict_proba(B); return P

    for i, j in ic_katlar(y, kopya, 5):
        f = bayrak_bul(X[i], y[i], K); A, B = bayrakla(X[i], f), bayrakla(X[j], f)
        for t, c in enumerate(G): O[t][j] = olas(kur(c, A, y[i]), B)
    t = int(np.argmin([kayip(O[t][olc], y[olc]) for t in range(4)])); s = sicaklik(O[t][olc], y[olc]); f = bayrak_bul(X, y, K)
    return yumusak(s * np.log(kirp(olas(kur(G[t], bayrakla(X, f), y), bayrakla(XB, f)))))
