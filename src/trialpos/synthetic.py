"""
Synthetic legacy-XML trials for smoke tests only (moved from Daniel's notebook, section 4).
The results mean nothing; use them to check the pipeline runs without the real download.
"""
import random
from pathlib import Path
from xml.sax.saxutils import escape

DISEASES = ["Breast Neoplasms", "Diabetes Mellitus, Type 2", "Hypertension", "Asthma", "Alzheimer Disease",
            "Lung Neoplasms", "Depression", "HIV Infections", "Rheumatoid Arthritis", "Psoriasis"]
EASY = {"Hypertension", "Diabetes Mellitus, Type 2", "HIV Infections", "Psoriasis"}
MONTHS = ["January", "March", "June", "September", "November"]


def one(i, rng):
    phase = rng.choice(["Phase 1", "Phase 2", "Phase 2", "Phase 3", "Phase 1/Phase 2"])
    dis = rng.choice(DISEASES)
    sponsor = rng.choice(["Industry", "Industry", "Other", "NIH"])
    n_exc = rng.randint(2, 25)
    year = rng.randint(2003, 2019)
    # latent success probability
    z = 0.3 + (0.5 if dis in EASY else -0.4) + (0.4 if sponsor == "Industry" else 0) - 0.04 * n_exc \
        + {"Phase 1": 0.6, "Phase 1/Phase 2": 0.1, "Phase 2": -0.3, "Phase 3": 0.2}[phase] + rng.gauss(0, 0.6)
    success = z > 0
    r = rng.random()
    if r < 0.12:
        status, why = "Recruiting", ""
    elif not success and r < 0.5:
        status = "Terminated"
        why = rng.choice(["Lack of efficacy at interim analysis", "Safety concerns", "Slow enrollment",
                          "Business decision", "Sponsor decision", ""])
    else:
        status, why = "Completed", ""
    enroll = rng.randint(20, 600) if status == "Completed" else rng.randint(3, 80)
    pv = ""
    if status == "Completed" and rng.random() < 0.7:
        p = rng.uniform(0.0001, 0.04) if success else rng.uniform(0.06, 0.9)
        pv = f"""<clinical_results><outcome_list><outcome><type>Primary</type><title>x</title>
<analysis_list><analysis><p_value>{'&lt;' if p < 0.001 else ''}{max(p, 0.001):.3f}</p_value></analysis></analysis_list>
</outcome></outcome_list></clinical_results>"""
    inc = "\n".join(f"  - inclusion item {k}" for k in range(rng.randint(2, 10)))
    exc = "\n".join(f"  - exclusion item {k}" for k in range(n_exc))
    drug = f"Drug-{rng.randint(1, 300)}"
    countries = rng.sample(["United States", "Canada", "Germany", "China", "France", "Japan"], rng.randint(1, 3))
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<clinical_study>
<id_info><nct_id>NCT{i:08d}</nct_id></id_info>
<brief_title>{escape(f"Study of {drug} in {dis}")}</brief_title>
<sponsors><lead_sponsor><agency>Sponsor {rng.randint(1,50)}</agency><agency_class>{sponsor}</agency_class></lead_sponsor></sponsors>
<brief_summary><textblock>{escape(f"A randomized {'placebo-controlled ' if rng.random()<0.5 else ''}study of {drug} for {dis}.")}</textblock></brief_summary>
<overall_status>{status}</overall_status>
{f"<why_stopped>{escape(why)}</why_stopped>" if why else ""}
<start_date>{rng.choice(MONTHS)} {year}</start_date>
<completion_date>{rng.choice(MONTHS)} {year + 2}</completion_date>
<phase>{phase}</phase>
<study_type>Interventional</study_type>
<study_design_info><allocation>{rng.choice(["Randomized", "Non-Randomized"])}</allocation>
<intervention_model>Parallel Assignment</intervention_model><primary_purpose>Treatment</primary_purpose>
<masking>{rng.choice(["None (Open Label)", "Double (Participant, Investigator)", "Quadruple (Participant, Care Provider, Investigator, Outcomes Assessor)"])}</masking></study_design_info>
<primary_outcome><measure>m</measure></primary_outcome>
<number_of_arms>{rng.randint(1, 4)}</number_of_arms>
<enrollment type="{'Actual' if status != 'Recruiting' else 'Anticipated'}">{enroll}</enrollment>
<condition>{escape(dis)}</condition>
<intervention><intervention_type>Drug</intervention_type><intervention_name>{drug}</intervention_name></intervention>
<eligibility><criteria><textblock>Inclusion Criteria:
{inc}
Exclusion Criteria:
{exc}</textblock></criteria><gender>All</gender><minimum_age>18 Years</minimum_age><maximum_age>N/A</maximum_age>
<healthy_volunteers>{'Accepts Healthy Volunteers' if phase == 'Phase 1' else 'No'}</healthy_volunteers></eligibility>
{''.join(f'<location><facility><name>Site {k}</name></facility></location>' for k in range(rng.randint(1, 30)))}
<location_countries>{''.join(f'<country>{c}</country>' for c in countries)}</location_countries>
<oversight_info><has_dmc>{rng.choice(['Yes', 'No'])}</has_dmc></oversight_info>
{pv}
<condition_browse><mesh_term>{escape(dis)}</mesh_term></condition_browse>
</clinical_study>"""


def make_fixtures(n, out_dir):
    rng = random.Random(0)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(1, n + 1):
        p = out / f"NCT{i:08d}.xml"
        p.write_text(one(i, rng))
        paths.append(str(p))
    return paths

