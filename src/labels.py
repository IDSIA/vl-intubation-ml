"""English labels of the predictor variables (for SHAP plots and tables)."""
import re

LAB = {  # laboratory analytes
    "egfr": "eGFR (CKD-EPI)", "haemoglobin": "haemoglobin", "haemoglobin_oxymetrie": "haemoglobin (co-oximetry)",
    "kreatinin_abl": "creatinine (blood gas)", "kreatinin_p": "creatinine (plasma)", "pco2": "pCO2", "po2": "pO2",
}
VITAL = {"diastolic": "diastolic BP", "systolic": "systolic BP", "mean": "mean BP", "hf": "heart rate", "spo2": "SpO2"}
CLINIC = {
    1: "anaesthesia and pain therapy", 2: "angiology / interventional radiology", 3: "ophthalmology", 4: "gastroenterology",
    5: "obstetrics", 6: "vascular surgery", 7: "gynaecology", 8: "hand surgery", 9: "cardiac surgery", 10: "ENT",
    11: "intensive care", 12: "cardiology", 14: "neurosurgery", 15: "neurology", 16: "interventional neuroradiology",
    17: "emergency department", 18: "oncology", 19: "orthopaedics", 21: "plastic and reconstructive surgery", 22: "pneumology",
    24: "diagnostic radiology", 26: "cranio-maxillofacial surgery", 27: "radiotherapy", 28: "thoracic surgery", 29: "urology",
    30: "visceral surgery",
}
TUBE = {1: "ID 8", 2: "ID 7", 3: "ID 6.5", 4: "ID 6", 6: "ID 5", 7: "ID 4.5", 12: "ID 9", 14: "double-lumen 35 Fr", 15: "double-lumen 37 Fr",
        16: "double-lumen 39 Fr", 17: "double-lumen 41 Fr"}
FIXED = {
    "alter": "Age (years)",
    "praemed_gewicht": "Weight (kg)", "praemed_groesse": "Height (cm)", "praemed_spo2": "SpO2 before intubation (%)",
    "geschlecht_1": "Sex: male", "geschlecht_2": "Sex: female",
    "anaesthesieart_1": "Anaesthesia: general", "anaesthesieart_2": "Anaesthesia: combined general + regional",
    "anaesthesieart_4": "Anaesthesia: monitored care / stand-by", "anaesthesieart_5": "Anaesthesia: consultation",
    "atemweg_apnoeische_oxygenierung_0": "Apnoeic oxygenation: none", "atemweg_apnoeische_oxygenierung_1": "Apnoeic oxygenation: low-flow",
    "atemweg_apnoeische_oxygenierung_2": "Apnoeic oxygenation: high-flow (THRIVE)",
    "atemwegsmanagement_in_situ": "Airway device already in situ",
    "erfahrungsjahre_1": "Physician experience: 1–4 years", "erfahrungsjahre_2": "Physician experience: > 5 years",
    "erfahrungsjahre_aa_1": "Resident experience: 1–2 years", "erfahrungsjahre_aa_2": "Resident experience: 3–5 years",
    "funtion_der_ausf_hrenden_p_1": "Intubated by: senior consultant", "funtion_der_ausf_hrenden_p_2": "Intubated by: attending physician",
    "funtion_der_ausf_hrenden_p_3": "Intubated by: resident", "funtion_der_ausf_hrenden_p_4": "Intubated by: nurse anaesthetist",
    "titel_pflege_1": "Nurse anaesthetist: certified", "titel_pflege_2": "Nurse anaesthetist: in training",
    "praemed_aspirationsgefahr": "Aspiration risk", "praemed_barttraeger": "Beard", "praemed_kurzer_hals": "Short neck",
    "praemed_moef_kleiner_4cm": "Mouth opening < 4 cm", "praemed_tma_kleiner_6cm": "Thyromental distance < 6 cm",
    "praemed_verminderte_reklination": "Reduced neck extension",
    "praemed_mallampati_1": "Mallampati I", "praemed_mallampati_2": "Mallampati II", "praemed_mallampati_3": "Mallampati III",
    "praemed_mallampati_4": "Mallampati IV", "praemed_mallampati_5": "Mallampati not assessable",
    "praemed_resp_insuffizienz_1": "Respiratory insufficiency: partial",
    "praemed_resp_insuffizienz_2": "Respiratory insufficiency: partial, on oxygen",
    "praemed_resp_insuffizienz_3": "Respiratory insufficiency: global",
    "praemed_resp_insuffizienz_4": "Respiratory insufficiency: global, on oxygen",
    "respi_insuffizie_na": "Respiratory insufficiency (emergency admission)",
    "praemed_zahnstatus_nicht_einsehbar": "Dental status not assessable", "praemed_zahnstatus_ok_0": "Dental status: caution (damaged / loose teeth)",
    "praemed_zahnstatus_ok_1": "Dental status: normal",
    "praemed_zahnstatus_oben_1": "Upper teeth: partial denture", "praemed_zahnstatus_oben_2": "Upper teeth: full denture",
    "praemed_zahnstatus_oben_3": "Upper teeth: none", "praemed_zahnstatus_unten_1": "Lower teeth: partial denture",
    "praemed_zahnstatus_unten_2": "Lower teeth: full denture", "praemed_zahnstatus_unten_3": "Lower teeth: none",
    "rea_beschrieb_1": "Intubation during resuscitation (out of hospital)", "rea_beschrieb_2": "Resuscitation-associated intubation",
    "atemwegsmanagement_2": "Blade: C-MAC Macintosh", "atemwegsmanagement_3": "Blade: C-MAC D-Blade", "atemwegsmanagement_1": "Direct laryngoscopy",
    "atemweg_pogo_score": "POGO score",
}
# Terminology of the manuscript (clinicians, December 2026): "anatomical and physiological factors" instead of "HEAVEN criteria".
# Internal names (variable sets "HEAVEN + POGO", columns welche_heaven_kriterien___i) are unchanged; only what is displayed changes.
FACTORS = "Anatomical and physiological factors"
FACTOR_NAMES = {1: "Hypoxaemia", 2: "Obesity", 3: "Anatomical abnormalities", 4: "Vomit, blood or fluid", 5: "Exsanguination",
                6: "Restricted neck mobility"}
HEAVEN = {f"welche_heaven_kriterien___{i}": n for i, n in FACTOR_NAMES.items()}


def set_label(s: str) -> str:
    """Displayed name of a variable set or ranking benchmark."""
    if s == "HEAVEN count (ranking)":
        return "Number of anatomical and physiological factors (ranking)"
    return s.replace("HEAVEN", FACTORS)


def label(c: str) -> str:
    if c in HEAVEN:
        return HEAVEN[c]
    if c in FIXED:
        return FIXED[c]
    m = re.fullmatch(r"labor_([a-z_0-9]+?)(?:_(min|max|median))?", c)
    if m and m.group(1) in LAB:
        stat = m.group(2)
        lab = LAB[m.group(1)]
        cap = lab if lab.startswith("eGFR") else lab[0].upper() + lab[1:]
        return f"{stat.capitalize()} {lab}" if stat else f"{cap} measured (yes/no)"
    m = re.fullmatch(r"vital_([a-z0-9]+)_(min|max|median)", c)
    if m and m.group(1) in VITAL:
        return f"{m.group(2).capitalize()} {VITAL[m.group(1)]}"
    m = re.fullmatch(r"praemed_asa_klasse_(\d)", c)
    if m:
        return f"ASA class {m.group(1)}"
    m = re.fullmatch(r"haupteingriff_klinik_(\d+)", c)
    if m and int(m.group(1)) in CLINIC:
        return f"Clinic: {CLINIC[int(m.group(1))]}"
    m = re.fullmatch(r"atemwegsmanagement_tubusgroesse_(\d+)", c)
    if m and int(m.group(1)) in TUBE:
        return f"Tube size: {TUBE[int(m.group(1))]}"
    return c
