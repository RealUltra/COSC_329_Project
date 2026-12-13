import pandas as pd

from .config import DATASET_DIR, AT_RISK_RESULTS

def _to_numeric(series):
    return pd.to_numeric(series, errors="coerce")

def load_raw():
    out = {
        "courses": pd.read_csv(DATASET_DIR / "courses.csv"),
        "assessments": pd.read_csv(DATASET_DIR / "assessments.csv"),
        "studentInfo": pd.read_csv(DATASET_DIR / "studentInfo.csv"),
        "studentRegistration": pd.read_csv(DATASET_DIR / "studentRegistration.csv"),
        "studentAssessment": pd.read_csv(DATASET_DIR / "studentAssessment.csv"),
        "studentVle": pd.read_csv(DATASET_DIR / "studentVle.csv"),
        "vle": pd.read_csv(DATASET_DIR / "vle.csv"),
    }

    out["assessments"]["due_day"] = _to_numeric(out["assessments"]["date"])
    out["studentAssessment"]["submitted_day"] = _to_numeric(out["studentAssessment"]["date_submitted"])
    out["studentAssessment"]["score"] = _to_numeric(out["studentAssessment"]["score"])
    out["studentVle"]["date"] = _to_numeric(out["studentVle"]["date"])
    out["studentRegistration"]["date_registration"] = _to_numeric(out["studentRegistration"]["date_registration"])
    out["studentRegistration"]["date_unregistration"] = _to_numeric(out["studentRegistration"]["date_unregistration"])
    out["courses"]["length"] = out["courses"]["module_presentation_length"].astype(int)

    return out

def build_enrollments(raw):
    assessments = raw["assessments"]
    non_exam = assessments[assessments["assessment_type"] != "Exam"].copy()
    cutoff = (
        non_exam.groupby(["code_module", "code_presentation"])["due_day"]
        .min()
        .rename("cutoff_day")
        .reset_index()
    )

    enroll = raw["studentInfo"].merge(raw["studentRegistration"], on=["code_module", "code_presentation", "id_student"], how="inner")
    enroll = enroll.merge(raw["courses"], on=["code_module", "code_presentation"], how="inner")
    enroll = enroll.merge(cutoff, on=["code_module", "code_presentation"], how="inner")

    enroll["at_risk"] = enroll["final_result"].isin(AT_RISK_RESULTS).astype(int)

    return enroll

def build_assessments_joined(raw):
    out = raw["studentAssessment"].merge(
        raw["assessments"][["id_assessment", "code_module", "code_presentation", "due_day", "assessment_type", "weight"]],
        on="id_assessment",
        how="inner",
    )
    out = out.merge(raw["courses"], on=["code_module", "code_presentation"], how="inner")

    return out

def build_vle_joined(raw):
    return raw["studentVle"].merge(
        raw["vle"][["id_site", "activity_type"]], on="id_site", how="inner"
    )
