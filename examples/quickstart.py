"""Fit EVIDA to invented patients and read one prediction."""
import numpy as np
import pandas as pd

from evida import EVIDA

r = np.random.default_rng(0)
n = 600
event = r.random(n) < 0.3
creatinine = np.exp(r.normal(0, 0.3, n) + 0.35 * event)
X = pd.DataFrame(dict(
    age=r.normal(58, 11, n) + 8 * event,
    creatinine=creatinine,
    urea=35 * creatinine * np.exp(r.normal(0, 0.12, n)),  # says nearly the same as creatinine
    ejection_fraction=r.normal(45, 9, n) - 7 * event,
    ward=np.where(r.random(n) < 0.3 + 0.3 * event, "cardiology", r.choice(["internal", "surgery"], n)),
)).round(2)
X = X.mask(r.random(X.shape) < 0.1)  # some values were never measured
y = np.where(event, "event", "no event")

model = EVIDA().fit(X[:500], y[:500])  # nothing to set, nothing to impute
print(model.predict_proba(X[500:])[:3].round(3), model.classes_)

patient = X.iloc[[545]]
print(model.report(patient, target="event"))

print("\nThe same patient before the blood test:")
print(model.report(patient.assign(creatinine=np.nan, urea=np.nan), target="event"))

print("\nThe table behind one line of the report:")
print(model.evidence_table("ward", target="event").to_string(index=False))
