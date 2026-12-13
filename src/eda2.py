import pandas as pd
import numpy as np
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "dataset"

si = pd.read_csv(DATA / "studentInfo.csv")
sa = pd.read_csv(DATA / "studentAssessment.csv")
ass = pd.read_csv(DATA / "assessments.csv")
vle = pd.read_csv(DATA / "vle.csv")
svle = pd.read_csv(DATA / "studentVle.csv")
reg = pd.read_csv(DATA / "studentRegistration.csv")

print("=== id_student uniqueness ===")
print("studentInfo: total rows", len(si), "unique id_student:", si["id_student"].nunique())
print("id_student repeated across (module, presentation):", (si["id_student"].duplicated()).sum())
print()
dups = si[si["id_student"].duplicated(keep=False)].sort_values("id_student")
print(dups[["code_module", "code_presentation", "id_student", "final_result"]].head(20))
print()

print("=== parsed assessment due dates ===")
ass["date_num"] = pd.to_numeric(ass["date"], errors="coerce")
print(ass["date_num"].describe())
print("\nper module/presentation: first (earliest) assessment and its type")
first = ass.sort_values("date_num").groupby(["code_module", "code_presentation"]).first()
print(first[["id_assessment", "assessment_type", "date_num", "weight"]])

print("\n=== studentAssessment: parsed dates & scores ===")
sa["date_num"] = pd.to_numeric(sa["date_submitted"], errors="coerce")
sa["score_num"] = pd.to_numeric(sa["score"], errors="coerce")
print("date_submitted describe:")
print(sa["date_num"].describe())
print("\nscore describe:")
print(sa["score_num"].describe())
print("\nscore == '?' count:", (sa["score"] == "?").sum())
print("null score_num:", sa["score_num"].isna().sum())
print("null date_num:", sa["date_num"].isna().sum())

courses = pd.read_csv(DATA / "courses.csv")
print("id_assessment unique across assessments.csv?", ass["id_assessment"].is_unique)
sa["submitted_day"] = sa["date_num"]

sa2 = sa.merge(ass[["id_assessment", "code_module", "code_presentation", "date_num", "assessment_type"]],
               on="id_assessment", how="left")
sa2 = sa2.rename(columns={"date_num": "due_day"})
sa2 = sa2.merge(courses, on=["code_module", "code_presentation"], how="left")
sa2 = sa2.merge(si[["code_module", "code_presentation", "id_student", "final_result"]],
                on=["code_module", "code_presentation", "id_student"], how="left")
print("unmatched assessment rows:", sa2["final_result"].isna().sum())
print("submission day > course length count:",
      (sa2["submitted_day"] > sa2["module_presentation_length"]).sum())
print("submission day < 0 count:", (sa2["submitted_day"] < 0).sum())
print("submission day range:", sa2["submitted_day"].min(), sa2["submitted_day"].max())
print("max submission day per presentation:")
print(sa2.groupby(["code_module", "code_presentation"])["submitted_day"].max().sort_values(ascending=False))

print("\n=== is_banked by assessment type ===")
print(sa2.groupby("assessment_type")["is_banked"].agg(["mean", "count"]))

print("\n=== final_result vs score stats ===")
print(sa2.groupby("final_result")["score_num"].agg(["count", "mean", "median", "std"]))

print("\n=== VLE: id_student duplicates across presentations ===")
print("studentVle: total rows", len(svle), "unique (module,pres,student):",
      svle.groupby(["code_module", "code_presentation", "id_student"]).ngroups)
print("studentVle: unique id_student:", svle["id_student"].nunique())

print("\n=== students with data ===")
print("students in studentInfo:", si["id_student"].nunique())
print("students in studentVle:", svle["id_student"].nunique())
print("students in studentAssessment:", sa["id_student"].nunique())
print("students in studentRegistration:", reg["id_student"].nunique())

vle_students = set(svle["id_student"])
sa_students = set(sa["id_student"])
info_students = set(si["id_student"])
print("info - vle:", len(info_students - vle_students))
print("info - assessment:", len(info_students - sa_students))
print("vle - info:", len(vle_students - info_students))
print("assessment - info:", len(sa_students - info_students))

print("\n=== registration dates parsed ===")
reg["reg_num"] = pd.to_numeric(reg["date_registration"], errors="coerce")
reg["unreg_num"] = pd.to_numeric(reg["date_unregistration"], errors="coerce")
print("registration describe:")
print(reg["reg_num"].describe())
print("unregistration describe:")
print(reg["unreg_num"].describe())
print("unregistered (not '?'):", (reg["date_unregistration"] != "?").sum())

