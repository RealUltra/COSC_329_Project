import numpy as np
import pandas as pd

IMD_ORDER = {
    "0-10%": 0, "10-20": 1, "20-30%": 2, "30-40%": 3, "40-50%": 4,
    "50-60%": 5, "60-70%": 6, "70-80%": 7, "80-90%": 8, "90-100%": 9,
}
AGE_ORDER = {"0-35": 0, "35-55": 1, "55<=": 2}

FORUM_TYPE = "forumng"
KEYS = ["code_module", "code_presentation", "id_student"]

def _engagement_features(vle):
    g = vle.groupby(KEYS)
    total = g["sum_click"].sum()
    active_days = g["date"].nunique()
    daily = (
        vle.groupby(KEYS + ["date"])["sum_click"]
        .sum()
        .groupby(level=KEYS)
        .max()
    )
    last_day = g["date"].max()

    v = vle[vle["date"] >= vle["cutoff_day"] - 6]
    recent = v.groupby(KEYS)["sum_click"].sum()

    df = pd.DataFrame({
        "eng_total_clicks": total,
        "eng_active_days": active_days,
        "eng_max_daily_clicks": daily,
        "eng_last_activity_day": last_day,
        "eng_recent_7d_clicks": recent,
    }).reset_index()
    df = df.fillna(0.0)

    return df[KEYS + [
        "eng_total_clicks", "eng_active_days", "eng_max_daily_clicks",
        "eng_last_activity_day", "eng_recent_7d_clicks",
    ]]

def _interaction_features(vle):
    by_type = (
        vle.groupby(KEYS + ["activity_type"])["sum_click"]
        .sum()
        .reset_index()
        .rename(columns={"sum_click": "clicks"})
    )
    total = by_type.groupby(KEYS)["clicks"].sum()

    def type_clicks(t):
        m = by_type[by_type["activity_type"] == t]

        return m.groupby(KEYS)["clicks"].sum().rename(f"int_{t}_clicks")

    df = by_type.groupby(KEYS).agg(
        int_n_activity_types=("activity_type", "nunique"),
    ).reset_index()
    for t in (FORUM_TYPE, "quiz", "resource", "oucontent"):
        df = df.merge(type_clicks(t), on=KEYS, how="left")
    df = df.rename(columns={"int_forumng_clicks": "int_forum_clicks"})
    df = df.merge(total.rename("int_total_clicks"), on=KEYS, how="left")
    df["int_forum_fraction"] = np.where(df["int_total_clicks"] > 0,
                                        df["int_forum_clicks"] / df["int_total_clicks"], 0.0)
    df = df.fillna(0.0)

    return df

def _assessment_features(ass):
    ass = ass[ass["assessment_type"] != "Exam"].copy()
    sub = ass[ass["submitted_day"] <= ass["cutoff_day"]].copy()

    first = (
        ass.sort_values("due_day")
        .groupby(["code_module", "code_presentation"])
        .first()
        .reset_index()[["code_module", "code_presentation", "id_assessment", "due_day", "assessment_type", "weight"]]
        .rename(columns={
            "id_assessment": "first_assessment_id",
            "due_day": "first_due_day",
            "assessment_type": "first_type",
            "weight": "asg_first_weight",
        })
    )

    n_assess = (
        ass.groupby(["code_module", "code_presentation"])["id_assessment"]
        .nunique()
        .rename("asg_n_assessments")
        .reset_index()
    )
    n_assess = n_assess.merge(first, on=["code_module", "code_presentation"], how="left")

    res = ass.groupby(KEYS).size().rename("asg_n_rows").reset_index()

    agg = sub.groupby(KEYS).agg(
        asg_n_submitted=("id_assessment", "size"),
        asg_mean_score=("score", "mean"),
    ).reset_index()
    sub["sw"] = sub["score"] * sub["weight"]
    wagg = sub.groupby(KEYS).agg(_sw=("sw", "sum"), _w=("weight", "sum")).reset_index()
    wagg["asg_weighted_score"] = np.where(wagg["_w"] > 0, wagg["_sw"] / wagg["_w"], np.nan)
    agg = agg.merge(wagg[KEYS + ["asg_weighted_score"]], on=KEYS, how="left")
    agg = agg.fillna({"asg_mean_score": 0.0, "asg_weighted_score": 0.0, "asg_n_submitted": 0.0})

    sub2 = sub.merge(
        first[["code_module", "code_presentation", "first_assessment_id", "first_due_day"]],
        on=["code_module", "code_presentation"], how="left",
    )
    is_first = sub2[sub2["id_assessment"] == sub2["first_assessment_id"]].copy()
    is_first["lateness"] = (is_first["submitted_day"] - is_first["first_due_day"]).clip(lower=0)
    first_by_student = is_first.groupby(KEYS).agg(
        asg_first_score=("score", "max"),
        asg_first_submitted=("id_assessment", "size"),
        asg_first_lateness=("lateness", "max"),
    ).reset_index()
    first_by_student = first_by_student.fillna({"asg_first_score": 0.0,
                                                 "asg_first_submitted": 0.0,
                                                 "asg_first_lateness": 0.0})

    res = res.merge(agg, on=KEYS, how="left")
    res = res.merge(first_by_student, on=KEYS, how="left")
    res = res.merge(n_assess, on=["code_module", "code_presentation"], how="left")
    res = res.drop(columns=["asg_n_rows"])
    res = res.fillna(0.0)

    return res

def _student_features(enroll):
    df = enroll.copy()
    df["dem_age_band"] = df["age_band"].map(AGE_ORDER)
    df["dem_imd_band"] = df["imd_band"].map(IMD_ORDER)
    df["dem_imd_missing"] = (df["imd_band"] == "?").astype(int)
    df["dem_imd_band"] = df["dem_imd_band"].fillna(df["dem_imd_band"].median())
    df["dem_gender"] = (df["gender"] == "M").astype(int)
    df["dem_disability"] = (df["disability"] == "Y").astype(int)
    dummies = pd.get_dummies(df[["region", "highest_education"]], prefix=["region", "edu"], dtype=float)
    df = pd.concat([df.drop(columns=["region", "highest_education"]), dummies], axis=1)

    return df

def build_features(raw, enroll):
    vle = raw["studentVle"].merge(raw["vle"][["id_site", "activity_type"]], on="id_site", how="inner")
    cutoff = enroll[["code_module", "code_presentation", "cutoff_day"]].drop_duplicates()
    vle = vle.merge(cutoff, on=["code_module", "code_presentation"], how="inner")
    vle = vle[vle["date"] <= vle["cutoff_day"]]

    eng = _engagement_features(vle)
    inter = _interaction_features(vle)
    ass_joined = raw["studentAssessment"].merge(
        raw["assessments"][["id_assessment", "code_module", "code_presentation", "due_day", "assessment_type", "weight"]],
        on="id_assessment", how="inner",
    )
    ass_joined = ass_joined.merge(cutoff, on=["code_module", "code_presentation"], how="inner")
    ass_feats = _assessment_features(ass_joined)

    feat = _student_features(enroll)
    feat = feat.merge(eng, on=KEYS, how="inner")
    feat = feat.merge(inter, on=KEYS, how="inner")
    feat = feat.merge(ass_feats, on=KEYS, how="inner")

    feat["eng_recency"] = (feat["cutoff_day"] - feat["eng_last_activity_day"]).clip(lower=0)
    feat["eng_fraction_active_days"] = feat["eng_active_days"] / feat["cutoff_day"].replace(0, np.nan)

    return feat

FEATURES = [
    "eng_total_clicks", "eng_active_days", "eng_max_daily_clicks", "eng_recent_7d_clicks",
    "eng_recency", "eng_fraction_active_days",

    "int_n_activity_types", "int_forum_clicks", "int_forum_fraction",
    "int_quiz_clicks", "int_resource_clicks", "int_oucontent_clicks",

    "asg_n_assessments", "asg_n_submitted", "asg_mean_score", "asg_weighted_score",
    "asg_first_score", "asg_first_submitted", "asg_first_lateness", "asg_first_weight",

    "num_of_prev_attempts", "studied_credits", "dem_age_band", "dem_imd_band", "dem_imd_missing",
    "dem_gender", "dem_disability",
    "region_East Anglian Region", "region_East Midlands Region", "region_Ireland",
    "region_London Region", "region_North Region", "region_North Western Region",
    "region_Scotland", "region_South East Region", "region_South Region", "region_South West Region",
    "region_Wales", "region_West Midlands Region", "region_Yorkshire Region",
    "edu_A Level or Equivalent", "edu_HE Qualification", "edu_Lower Than A Level",
    "edu_No Formal quals", "edu_Post Graduate Qualification",
]
