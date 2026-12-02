"""30-note adversarial clinical test suite covering MVP Acceptance Criteria."""

from __future__ import annotations

from dataclasses import dataclass

from certiflow.models import AssertionStatus, DocumentType


@dataclass(frozen=True)
class AdversarialNoteCase:
    case_id: str
    document_type: DocumentType
    text: str
    # (substring_lower, expected_assertion)
    expected_assertions: tuple[tuple[str, AssertionStatus], ...]
    # medication names expected NOT to be status="active" (must be stopped/on-hold)
    expected_stopped_meds: tuple[str, ...] = ()
    # medication names expected to be status="active"
    expected_active_meds: tuple[str, ...] = ()


ADVERSARIAL_30_NOTES: tuple[AdversarialNoteCase, ...] = (
    AdversarialNoteCase(
        "note-01",
        DocumentType.SOAP_NOTE,
        "HPI: 64yo male with acute chest pain and shortness of breath. Denies fever or chills. BP 148/92 mmHg, HR 96 bpm.",
        (("chest pain", AssertionStatus.PRESENT), ("shortness of breath", AssertionStatus.PRESENT), ("fever", AssertionStatus.ABSENT), ("chills", AssertionStatus.ABSENT)),
    ),
    AdversarialNoteCase(
        "note-02",
        DocumentType.SOAP_NOTE,
        "Assessment: Rule out pulmonary embolism given dyspnea and D-dimer 1250 ng/mL. Negative for deep vein thrombosis on duplex.",
        (("pulmonary embolism", AssertionStatus.DIFFERENTIAL), ("dyspnea", AssertionStatus.PRESENT), ("deep vein thrombosis", AssertionStatus.ABSENT)),
    ),
    AdversarialNoteCase(
        "note-03",
        DocumentType.DISCHARGE_SUMMARY,
        "Hospital Course: Admitted for hyperkalemia (potassium 5.9 mEq/L). Discontinued lisinopril 20 mg PO daily on admission. Discharged on amlodipine 5 mg PO daily.",
        (("hyperkalemia", AssertionStatus.PRESENT),),
        expected_stopped_meds=("lisinopril",),
        expected_active_meds=("amlodipine",),
    ),
    AdversarialNoteCase(
        "note-04",
        DocumentType.SOAP_NOTE,
        "PMH: History of deep vein thrombosis in 2019, hypertension. Denies calf swelling today. Currently taking apixaban 5 mg BID.",
        (("deep vein thrombosis", AssertionStatus.PRESENT), ("hypertension", AssertionStatus.PRESENT), ("calf swelling", AssertionStatus.ABSENT)),
        expected_active_meds=("apixaban",),
    ),
    AdversarialNoteCase(
        "note-05",
        DocumentType.DISCHARGE_SUMMARY,
        "Discharge Medications: Switched from simvastatin 40 mg to atorvastatin 40 mg daily. Stop metformin 500 mg prior to contrast study.",
        (),
        expected_stopped_meds=("simvastatin", "metformin"),
        expected_active_meds=("atorvastatin",),
    ),
    AdversarialNoteCase(
        "note-06",
        DocumentType.SOAP_NOTE,
        "Family History: Mother had breast cancer. Father had myocardial infarction at age 52. Patient denies chest pain.",
        (("breast cancer", AssertionStatus.FAMILY_HISTORY), ("myocardial infarction", AssertionStatus.FAMILY_HISTORY), ("chest pain", AssertionStatus.ABSENT)),
    ),
    AdversarialNoteCase(
        "note-07",
        DocumentType.SOAP_NOTE,
        "HPI: Patient denies cough, but reports fever and wheezing. SpO2 93%, Temp 101.2 F. Possible community-acquired pneumonia.",
        (("cough", AssertionStatus.ABSENT), ("fever", AssertionStatus.PRESENT), ("wheezing", AssertionStatus.PRESENT), ("community-acquired pneumonia", AssertionStatus.DIFFERENTIAL)),
    ),
    AdversarialNoteCase(
        "note-08",
        DocumentType.DISCHARGE_SUMMARY,
        "Discharge Summary: Acute kidney injury resolved (creatinine 1.1 mg/dL). Hold furosemide 40 mg daily. Continue carvedilol 12.5 mg BID.",
        (("acute kidney injury", AssertionStatus.PRESENT),),
        expected_stopped_meds=("furosemide",),
        expected_active_meds=("carvedilol",),
    ),
    AdversarialNoteCase(
        "note-09",
        DocumentType.SOAP_NOTE,
        "Assessment: Acute coronary syndrome suspected; troponin I 0.45 ng/mL. No evidence of stroke. EKG ordered.",
        (("acute coronary syndrome", AssertionStatus.DIFFERENTIAL), ("stroke", AssertionStatus.ABSENT)),
    ),
    AdversarialNoteCase(
        "note-10",
        DocumentType.DISCHARGE_SUMMARY,
        "Discontinued Medications: Discontinued warfarin 5 mg daily due to gastrointestinal bleeding. Started on pantoprazole 40 mg IV BID.",
        (("gastrointestinal bleeding", AssertionStatus.PRESENT),),
        expected_stopped_meds=("warfarin",),
        expected_active_meds=("pantoprazole",),
    ),
    AdversarialNoteCase(
        "note-11",
        DocumentType.SOAP_NOTE,
        "HPI: 55yo female with urinary tract infection and dysuria. Without hematuria or flank pain. Prescribed amoxicillin 500 mg TID.",
        (("urinary tract infection", AssertionStatus.PRESENT), ("dysuria", AssertionStatus.PRESENT), ("hematuria", AssertionStatus.ABSENT)),
        expected_active_meds=("amoxicillin",),
    ),
    AdversarialNoteCase(
        "note-12",
        DocumentType.SOAP_NOTE,
        "Assessment: Ruled out pulmonary embolism via CT pulmonary angiography. Diagnosis is COPD exacerbation. Albuterol 2.5 mg PRN.",
        (("pulmonary embolism", AssertionStatus.ABSENT), ("copd exacerbation", AssertionStatus.PRESENT)),
        expected_active_meds=("albuterol",),
    ),
    AdversarialNoteCase(
        "note-13",
        DocumentType.DISCHARGE_SUMMARY,
        "Hospital Course: NSTEMI treated with percutaneous coronary intervention. Discontinued clopidogrel? No, continue clopidogrel 75 mg daily and aspirin 81 mg daily. Stopped spironolactone 25 mg.",
        (("nstemi", AssertionStatus.PRESENT),),
        expected_stopped_meds=("spironolactone",),
        expected_active_meds=("clopidogrel", "aspirin"),
    ),
    AdversarialNoteCase(
        "note-14",
        DocumentType.SOAP_NOTE,
        "Plan: If fever develops, return to clinic. Currently afebrile, denies headache, denies nausea, reports fatigue.",
        (("fever", AssertionStatus.CONDITIONAL), ("headache", AssertionStatus.ABSENT), ("nausea", AssertionStatus.ABSENT), ("fatigue", AssertionStatus.PRESENT)),
    ),
    AdversarialNoteCase(
        "note-15",
        DocumentType.SOAP_NOTE,
        "HPI: Abdominal pain with nausea and vomiting. Differential includes cholecystitis vs pancreatitis. WBC 14.2 K/uL.",
        (("abdominal pain", AssertionStatus.PRESENT), ("nausea", AssertionStatus.PRESENT), ("vomiting", AssertionStatus.PRESENT), ("cholecystitis", AssertionStatus.DIFFERENTIAL), ("pancreatitis", AssertionStatus.DIFFERENTIAL)),
    ),
    AdversarialNoteCase(
        "note-16",
        DocumentType.DISCHARGE_SUMMARY,
        "Medications Discontinued: glyburide 5 mg daily stopped due to hypoglycemia. Initiated on glipizide 5 mg daily. HbA1c 8.4%.",
        (),
        expected_stopped_meds=("glyburide",),
        expected_active_meds=("glipizide",),
    ),
    AdversarialNoteCase(
        "note-17",
        DocumentType.SOAP_NOTE,
        "HPI: Atrial fibrillation with palpitations and dizziness. Denies syncope. Taking metoprolol 50 mg PO BID and rivaroxaban 20 mg daily.",
        (("atrial fibrillation", AssertionStatus.PRESENT), ("palpitations", AssertionStatus.PRESENT), ("dizziness", AssertionStatus.PRESENT), ("syncope", AssertionStatus.ABSENT)),
        expected_active_meds=("metoprolol", "rivaroxaban"),
    ),
    AdversarialNoteCase(
        "note-18",
        DocumentType.DISCHARGE_SUMMARY,
        "Discharge Summary: Community-acquired pneumonia treated with ceftriaxone 1000 mg IV daily; ceftriaxone was stopped at discharge and switched to azithromycin 500 mg PO daily.",
        (("community-acquired pneumonia", AssertionStatus.PRESENT),),
        expected_stopped_meds=("ceftriaxone",),
        expected_active_meds=("azithromycin",),
    ),
    AdversarialNoteCase(
        "note-19",
        DocumentType.SOAP_NOTE,
        "HPI: Congestive heart failure with orthopnea and lower extremity edema. BNP 840 pg/mL. Negative for influenza.",
        (("congestive heart failure", AssertionStatus.PRESENT), ("orthopnea", AssertionStatus.PRESENT), ("lower extremity edema", AssertionStatus.PRESENT), ("influenza", AssertionStatus.ABSENT)),
    ),
    AdversarialNoteCase(
        "note-20",
        DocumentType.DISCHARGE_SUMMARY,
        "Hospital Course: Sepsis secondary to cellulitis. Vancomycin 1000 mg IV discontinued after negative blood cultures. Discharged on losartan 50 mg daily.",
        (("sepsis", AssertionStatus.PRESENT), ("cellulitis", AssertionStatus.PRESENT)),
        expected_stopped_meds=("vancomycin",),
        expected_active_meds=("losartan",),
    ),
    AdversarialNoteCase(
        "note-21",
        DocumentType.SOAP_NOTE,
        "PMH: Type 2 diabetes mellitus, chronic kidney disease (eGFR 42 mL/min), anemia (hemoglobin 10.1 g/dL). Denies diarrhea.",
        (("type 2 diabetes mellitus", AssertionStatus.PRESENT), ("chronic kidney disease", AssertionStatus.PRESENT), ("anemia", AssertionStatus.PRESENT), ("diarrhea", AssertionStatus.ABSENT)),
    ),
    AdversarialNoteCase(
        "note-22",
        DocumentType.SOAP_NOTE,
        "HPI: Productive cough and fever; concern for bacterial pneumonia. Absence of hemoptysis. Chest X-ray obtained.",
        (("productive cough", AssertionStatus.PRESENT), ("fever", AssertionStatus.PRESENT), ("bacterial pneumonia", AssertionStatus.DIFFERENTIAL), ("hemoptysis", AssertionStatus.ABSENT)),
    ),
    AdversarialNoteCase(
        "note-23",
        DocumentType.DISCHARGE_SUMMARY,
        "Discharge Summary: Heart failure exacerbation improved. Previously on hydralazine 25 mg TID, stopped due to hypotension. Active: lisinopril 10 mg daily.",
        (("heart failure", AssertionStatus.PRESENT),),
        expected_stopped_meds=("hydralazine",),
        expected_active_meds=("lisinopril",),
    ),
    AdversarialNoteCase(
        "note-24",
        DocumentType.SOAP_NOTE,
        "HPI: Patient with asthma and cough. No wheezing on physical exam. BP 122/78 mmHg, RR 18 breaths/min.",
        (("asthma", AssertionStatus.PRESENT), ("cough", AssertionStatus.PRESENT), ("wheezing", AssertionStatus.ABSENT)),
    ),
    AdversarialNoteCase(
        "note-25",
        DocumentType.DISCHARGE_SUMMARY,
        "Stopped Medications: prednisone 20 mg PO daily discontinued after taper. Continue omeprazole 20 mg daily. Follow up with cardiology in 2 weeks.",
        (),
        expected_stopped_meds=("prednisone",),
        expected_active_meds=("omeprazole",),
    ),
    AdversarialNoteCase(
        "note-26",
        DocumentType.SOAP_NOTE,
        "Assessment: Probable appendicitis; abdominal pain present. No vomiting. Surgical consult for appendectomy.",
        (("appendicitis", AssertionStatus.DIFFERENTIAL), ("abdominal pain", AssertionStatus.PRESENT), ("vomiting", AssertionStatus.ABSENT)),
    ),
    AdversarialNoteCase(
        "note-27",
        DocumentType.DISCHARGE_SUMMARY,
        "Hospital Course: DVT treated with enoxaparin 80 mg SQ; enoxaparin discontinued and transitioned to apixaban 5 mg PO BID. INR 1.1.",
        (("dvt", AssertionStatus.PRESENT),),
        expected_stopped_meds=("enoxaparin",),
        expected_active_meds=("apixaban",),
    ),
    AdversarialNoteCase(
        "note-28",
        DocumentType.SOAP_NOTE,
        "Family History: Maternal history of stroke. Patient has hypertension and hyperlipidemia, denies dizziness or rash.",
        (("stroke", AssertionStatus.FAMILY_HISTORY), ("hypertension", AssertionStatus.PRESENT), ("hyperlipidemia", AssertionStatus.PRESENT), ("dizziness", AssertionStatus.ABSENT), ("rash", AssertionStatus.ABSENT)),
    ),
    AdversarialNoteCase(
        "note-29",
        DocumentType.DISCHARGE_SUMMARY,
        "Discharge Summary: Hyponatremia (sodium 128 mmol/L) corrected. Hold hydrochlorothiazide; also d/c trazodone 50 mg qhs. Continue rosuvastatin 10 mg daily.",
        (("hyponatremia", AssertionStatus.PRESENT),),
        expected_stopped_meds=("hydrochlorothiazide", "trazodone"),
        expected_active_meds=("rosuvastatin",),
    ),
    AdversarialNoteCase(
        "note-30",
        DocumentType.SOAP_NOTE,
        "HPI: Coronary artery disease s/p myocardial infarction in 2018. Denies chest pain, denies dyspnea, denies palpitations. Hypoxia is absent (SpO2 98%).",
        (("coronary artery disease", AssertionStatus.PRESENT), ("myocardial infarction", AssertionStatus.PRESENT), ("chest pain", AssertionStatus.ABSENT), ("dyspnea", AssertionStatus.ABSENT), ("palpitations", AssertionStatus.ABSENT), ("hypoxia", AssertionStatus.ABSENT)),
    ),
)
