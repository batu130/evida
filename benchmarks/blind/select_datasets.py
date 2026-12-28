"""Rule that gives datasets.csv (and used.csv, the sets left out because they had been used before). It reads only the published description of BeyondArena, never the data.

    pip download --no-deps tabarena==0.1.0 data-foundry==0.0.5      # metadata of the suite (wheels are zip files)
    python select_datasets.py tabarena-0.1.0-py3-none-any.whl data_foundry-0.0.5-py3-none-any.whl
"""
import io
import re
import sys
import zipfile

import pandas as pd

# Data sets of the suite that had been used while EVIDA was developed or in the first study, under any name, with the reason.
USED = {
    "churn": "PMLB churn", "coil_2000": "PMLB coil2000", "credit_g": "PMLB credit_approval_germany", "splice": "PMLB splice and dna",
    "credit_approval": "PMLB credit_approval_australia (same source)", "ecoli_proteins": "PMLB ecoli", "horse_colic_survival": "PMLB horse_colic",
    "heart_disease_cleveland": "external validation of the first study", "heart_disease_hungary": "external validation of the first study",
    "heart_disease_va_long_beach": "external validation of the first study", "heart_failure_followup_survival": "general set cardiac_failure_df",
    "hepatitis_survival_prediction": "PMLB hepatitis", "ljubljana_breast_cancer": "PMLB breast_cancer",
    "south_africa_coronary_heart_disease": "PMLB saheart", "thyroid_discordant": "PMLB dis",
    "early_stage_diabetes_risk_prediction": "general set diabetes_data (same source)",
}


def main(suite, foundry):
    z = zipfile.ZipFile(suite)
    T = pd.read_csv(io.BytesIO(z.read("tabarena/benchmark/task/metadata/sources/data/BeyondArena_tasks_metadata.csv")))
    T = T[(T.repeat == 0) & (T.fold == 0)].set_index("dataset_name")
    ids = dict(re.findall(r'"([a-z0-9_]+)/((?:versions/)?[0-9a-f-]{36})"', zipfile.ZipFile(foundry).read("data_foundry/collections/_registry.py").decode()))
    steps = [("classification", T.is_classification), ("random split, that is, rows treated as independent", T.task_type == "random"),
             ("2 to 5 classes", T.num_classes.between(2, 5)), ("at most 200 features", T.num_features <= 200), ("not used before", ~T.index.isin(USED))]
    keep = pd.Series(True, T.index)
    print(f"{len(T)} data sets in the suite")
    for name, rule in steps:
        gone = keep & ~rule
        keep &= rule
        print(f"{name}: {keep.sum()} left; out: {', '.join(T.index[gone]) if gone.sum() < 25 else gone.sum()}")
    out = T.loc[keep, ["num_instances", "num_features", "num_classes", "missing_value_fraction", "domain", "source"]].copy()
    out.insert(0, "uuid", [ids[n] for n in out.index])
    out.columns = ["uuid", "rows", "features", "classes", "missing", "domain", "source"]
    out.index.name = "name"
    out["missing"] = out["missing"].round(4)
    out.sort_index().to_csv("datasets.csv")
    pd.DataFrame({"uuid": [ids[n] for n in sorted(USED)]}, index=pd.Index(sorted(USED), name="name")).to_csv("used.csv")


if __name__ == "__main__":
    main(*sys.argv[1:3])
