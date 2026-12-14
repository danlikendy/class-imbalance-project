"""Run as python -m examples.risk on Linux. All data are generated locally."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import time
import threading
import psutil
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import brier_score_loss, average_precision_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import make_pipeline
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier


def measure(fn):
    proc = psutil.Process()
    rss = [proc.memory_info().rss]
    stop = threading.Event()

    def watch():
        while not stop.wait(.002):
            rss.append(proc.memory_info().rss)

    thread = threading.Thread(target=watch)
    thread.start()
    start = time.perf_counter()
    try:
        fitted = fn()
        ms = (time.perf_counter() - start) * 1000
        rss.append(proc.memory_info().rss)
    finally:
        stop.set()
        thread.join()
    return fitted, ms, max(rss)/2**20, (max(rss)-rss[0])/2**20


def threshold(y, p, target=.75):
    fpr, recall, t = roc_curve(y, p, drop_intermediate=False)
    cost = np.rint(fpr*(y == 0).sum()) + 5*np.rint((1-recall)*y.sum())
    return t[np.argmin(np.where(recall >= target, cost, np.inf))]


def decision(y, p, t):
    fn = int(((p < t) & (y == 1)).sum())
    fp = int(((p >= t) & (y == 0)).sum())
    return dict(fn=fn, fp=fp, recall=1-fn/y.sum(), cost=5*fn+fp)


def trial(seed):
    X, y = make_classification(n_samples=6000, n_features=16, n_informative=8,
                               weights=[.95,.05], flip_y=.02, random_state=seed)
    X = StandardScaler().fit(X[:3000]).transform(X)
    yc, yv, yt = np.split(y[3000:], [900,1800])
    for method, sampler in [('raw',None), ('weighted',None), ('ros',RandomOverSampler),
                            ('rus',RandomUnderSampler), ('smote',SMOTE)]:
        w = 'balanced' if method == 'weighted' else None
        models = dict(
            LR=LogisticRegression(class_weight=w, max_iter=500),
            RF=RandomForestClassifier(n_estimators=80, random_state=seed, n_jobs=1, class_weight=w),
            Cat=CatBoostClassifier(iterations=80, depth=6, learning_rate=.1, verbose=False,
                                   random_seed=seed, thread_count=1, allow_writing_files=False,
                                   auto_class_weights='Balanced' if w else None),
            LGBM=LGBMClassifier(n_estimators=80, random_state=seed, n_jobs=1,
                                verbosity=-1, class_weight=w, force_col_wise=True))
        for name, model in models.items():
            def train():
                x, a = X[:3000], y[:3000]
                if sampler:
                    x, a = sampler(random_state=seed).fit_resample(x, a)
                return model.fit(x, a)
            fitted, ms, rss, delta = measure(train)
            p = fitted.predict_proba(X[3000:])[:,1]
            z = logit(p.clip(1e-8, 1-1e-8))[:,None]
            cal = LogisticRegression(C=1e6).fit(z[:900], yc)
            q = cal.predict_proba(z[1800:])[:,1]
            val, test = p[900:1800], p[1800:]
            t = threshold(yv, val)
            guard = decision(yt, test, threshold(yv, val, .85))
            yield dict(seed=seed, model=name, method=method, ms=ms, rss_mib=rss,
                       **{"guard_"+k:v for k,v in guard.items()},
                       growth_mib=delta, prevalence=yt.mean(), mean_p=test.mean(), mean_cal=q.mean(),
                       brier=brier_score_loss(yt,test), calibrated=brier_score_loss(yt,q),
                       ap=average_precision_score(yt,test), threshold=t,
                       half_cost=decision(yt,test,.5)['cost'], half_recall=decision(yt,test,.5)['recall'],
                       **decision(yt,test,t))


def leakage(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(2000,12))
    y = rng.permutation(np.repeat([0,1],[1900,100]))
    for sampler in (RandomOverSampler, SMOTE):
        for early in (True, False):
            op = sampler(random_state=seed)
            clf = KNeighborsClassifier(1)
            if early:
                x, a = op.fit_resample(X,y)
            else:
                x, a = X,y
                clf = make_pipeline(op,clf)
            folds = StratifiedKFold(5, shuffle=True, random_state=seed)
            scores = cross_val_score(clf,x,a,cv=folds,scoring='balanced_accuracy')
            yield dict(seed=seed, sampler=sampler.__name__, before_cv=early, ba=scores.mean())


if __name__ == '__main__':
    for name, fn in [("risk",trial), ("leakage",leakage)]:
        rows = []
        for i in range(10):
            rows.extend(fn(i))
            print(name, i, flush=True)
        pd.DataFrame(rows).to_csv('results/'+name+'.csv',index=False)
