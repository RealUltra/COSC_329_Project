import pandas as pd
import numpy as np
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "dataset"

def load():
    df = {
        "courses": pd.read_csv(DATA / "courses.csv"),
        "assessments": pd.read_csv(DATA / "assessments.csv"),
        "studentInfo": pd.read_csv(DATA / "studentInfo.csv"),
        "studentRegistration": pd.read_csv(DATA / "studentRegistration.csv"),
        "studentAssessment": pd.read_csv(DATA / "studentAssessment.csv"),
        "studentVle": pd.read_csv(DATA / "studentVle.csv"),
        "vle": pd.read_csv(DATA / "vle.csv"),
    }

    return df

def main():
    df = load()

    print("=" * 70)
    print("SHAPES")
    for name, d in df.items():
        print(f"  {name:20s} {d.shape}")

    print("=" * 70)
    print("TARGET: final_result")
    print(df["studentInfo"]["final_result"].value_counts(dropna=False))
    print()

    print("=" * 70)
    print("MISSING / NULLS (per file)")
    for name, d in df.items():
        print(f"  {name:20s} {d.isna().sum().sum()} nulls")
    for name, d in df.items():
        for col in d.columns:
            n_null = d[col].isna().sum()
            if n_null:
                print(f"    {name}.{col}: {n_null}")

    print("=" * 70)
    print("STUDENT INFO: per presentation counts")
    print(df["studentInfo"].groupby(["code_module", "code_presentation"]).size())
    print()
    print("final_result by presentation:")
    print(df["studentInfo"].groupby(["code_module", "code_presentation"])["final_result"].agg(
        lambda s: s.value_counts().to_dict()))

    print("=" * 70)
    print("ASSESSMENTS: types, day ranges, weights")
    print(df["assessments"]["assessment_type"].value_counts())
    print()
    print("day range per module/presentation:")
    print(df["assessments"].groupby(["code_module", "code_presentation"])["date"]
          .agg(["min", "max", "count"]))
    print()
    print("assessment type by module (first rows):")
    print(df["assessments"].head(20).to_string())

    print("=" * 70)
    print("COURSES: presentation lengths")
    print(df["courses"].to_string())

    print("=" * 70)
    print("VLE: activity types")
    print(df["vle"]["activity_type"].value_counts())
    print()
    print("week_from/week_to missing counts:")
    print(df["vle"][["week_from", "week_to"]].isna().sum())

    print("=" * 70)
    print("STUDENT VLE: day range, per presentation")
    v = df["studentVle"]
    print("date min/max:", v["date"].min(), v["date"].max())
    print(v.groupby(["code_module", "code_presentation"])["date"].agg(["min", "max", "count"]))
    print()
    print("sum_click stats:")
    print(v["sum_click"].describe())
    print("distinct students:", v["id_student"].nunique())
    print("distinct sites:", v["id_site"].nunique())

    print("=" * 70)
    print("STUDENT ASSESSMENT: day range, scores")
    sa = df["studentAssessment"]
    print("date_submitted min/max:", sa["date_submitted"].min(), sa["date_submitted"].max())
    print("score min/max:", sa["score"].min(), sa["score"].max())
    print("score nulls:", sa["score"].isna().sum())
    print("is_banked values:", sa["is_banked"].unique())
    print()
    print("nulls in date_submitted:", sa["date_submitted"].isna().sum())

    print("=" * 70)
    print("REGISTRATION: date values")
    r = df["studentRegistration"]
    print("date_registration min/max:", r["date_registration"].min(), r["date_registration"].max())
    print("date_unregistration min/max:", r["date_unregistration"].min(), r["date_unregistration"].max())
    print("unique date_registration:", r["date_registration"].nunique())
    print("unique date_unregistration:", r["date_unregistration"].nunique())
    print("sample unregistration values:", r["date_unregistration"].dropna().unique()[:20])

    print("=" * 70)
    print("JOIN CHECK: studentInfo vs studentRegistration vs studentAssessment vs studentVle")
    si = df["studentInfo"]
    print("studentInfo unique (module, presentation, student):",
          si.groupby(["code_module", "code_presentation", "id_student"]).size().min(),
          "max",
          si.groupby(["code_module", "code_presentation", "id_student"]).size().max())
    reg = df["studentRegistration"]
    print("studentRegistration unique (module, presentation, student):",
          reg.groupby(["code_module", "code_presentation", "id_student"]).size().min(),
          "max",
          reg.groupby(["code_module", "code_presentation", "id_student"]).size().max())
    sa = df["studentAssessment"]
    print("studentAssessment unique (module, presentation, student):",
          sa.groupby(["code_module", "code_presentation", "id_student"]).size().min(),
          "max",
          sa.groupby(["code_module", "code_presentation", "id_student"]).size().max())
    v = df["studentVle"]
    print("studentVle unique (module, presentation, student):",
          v.groupby(["code_module", "code_presentation", "id_student"]).size().min(),
          "max",
          v.groupby(["code_module", "code_presentation", "id_student"]).size().max())

    print()
    print("students with >=1 VLE row:", v["id_student"].nunique())
    print("students with >=1 assessment row:", sa["id_student"].nunique())
    print("students in studentInfo:", si["id_student"].nunique())

    print()
    print("assessments per student (by module/presentation):")
    per = sa.groupby(["code_module", "code_presentation", "id_student"]).size()
    print(per.describe())

if __name__ == "__main__":
    main()
