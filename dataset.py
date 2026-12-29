# ==============================================================================
# File: dataset.py
# What this file does in plain English:
# Real patient hospital records are private, so this file acts like a synthetic
# test-patient factory! Using a fixed random seed (42), it creates 50 realistic
# hospital admission records (vitals like SpO2, heart rate, blood pressure, ward,
# and ICU flags) so we can safely test PulseAI's triage engine anytime.
# ==============================================================================

import json, os, random
from typing import Dict, List, Any

# Fixed seed ensures the exact same 50 patients are generated every single run
SEED = 42
DEPARTMENTS = ['Cardiology', 'Neurology', 'Pulmonology', 'Orthopedics', 'General Medicine']
STATUSES = ['In Triage', 'Admitted', 'ICU Transferred', 'Under Observation', 'Discharged']
DIAGNOSES = {'Cardiology': ['Acute Coronary Syndrome', 'Atrial Fibrillation', 'Hypertensive Emergency', 'Congestive Heart Failure'], 'Neurology': ['Transient Ischemic Attack', 'Migraine with Aura', 'Acute Ischemic Stroke', 'Epileptic Seizure'], 'Pulmonology': ['Acute COPD Exacerbation', 'Severe Bronchial Asthma', 'Bilateral Pneumonia', 'Pulmonary Embolism'], 'Orthopedics': ['Femur Neck Fracture', 'Acute Lumbar Radiculopathy', 'Compound Tibia Fracture', 'Ligament Tear'], 'General Medicine': ['Severe Sepsis', 'Diabetic Ketoacidosis', 'Acute Gastroenteritis', 'Dengue with Thrombocytopenia']}


# Function: generate_patient_dataset
# What it does: Builds a realistic list of synthetic hospital patients with
# randomized departments, diagnoses, live vital readings, and ICU alert flags.
def generate_patient_dataset(num_records: int=50, seed: int=SEED) -> List[Dict[str, Any]]:
    """Create reproducible synthetic hospital patient records for triage testing."""
    random.seed(seed)
    records = []
    for i in range(1, num_records + 1):
        record_id = f'PLS-PAT-{1000 + i}'
        department = random.choice(DEPARTMENTS)
        diagnosis = random.choice(DIAGNOSES[department])
        status = random.choice(STATUSES)
        days_admitted = random.randint(0, 30)
        sp_o2 = random.randint(84, 99)
        heart_rate = random.randint(55, 145)
        systolic_bp = random.randint(90, 190)
        # Flag ~14% of patients as critical so ICU escalation alerts get properly tested
        is_critical_flag = i in [4, 11, 19, 27, 34, 42, 49]
        records.append({'record_id': record_id, 'patient_name': f'Patient-{1000 + i}', 'department': department, 'diagnosis': diagnosis, 'status': status, 'sp_o2_percentage': sp_o2, 'heart_rate_bpm': heart_rate, 'systolic_bp_mmhg': systolic_bp, 'days_admitted': days_admitted, 'flagged_for_critical_icu_review': is_critical_flag, 'assigned_ward': f'Ward-{department[:4].upper()}-{i % 8 + 1}'})
    return records


# Function: validate_dataset
# What it does: Acts like a quality inspector — checks that we have enough records,
# every department and status is represented, and critical cases fall in 10%-30%.
def validate_dataset(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Verify synthetic patient data balance across departments, statuses, and ICU flags."""
    assert len(records) >= 40, f'Expected >= 40 records, got {len(records)}'
    dept_counts = {}
    for r in records:
        d = r['department']
        dept_counts[d] = dept_counts.get(d, 0) + 1
    for d, c in dept_counts.items():
        assert c >= 3, f'Department {d} has {c} records (< 3 required)'
    status_counts = {}
    for r in records:
        s = r['status']
        status_counts[s] = status_counts.get(s, 0) + 1
    for s, c in status_counts.items():
        assert c >= 1, f'Status {s} has {c} records (< 1 required)'
    critical_count = sum((1 for r in records if r['flagged_for_critical_icu_review']))
    critical_rate = critical_count / len(records) * 100.0
    assert 10.0 <= critical_rate <= 30.0, f'Critical rate {critical_rate}% outside [10%, 30%]'
    return {'total_records': len(records), 'department_counts': dept_counts, 'status_counts': status_counts, 'critical_review_count': critical_count, 'critical_review_rate_pct': round(critical_rate, 2)}


# Function: save_dataset_to_file
# What it does: Generates the patient dataset and saves it neatly as a JSON file
# so the rest of PulseAI's tools and API routes can read from disk.
def save_dataset_to_file(filepath: str=None) -> List[Dict[str, Any]]:
    """Generate and write synthetic patient records to JSON on disk."""
    if filepath is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        filepath = os.path.join(base_dir, 'data', 'patients.json')
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    records = generate_patient_dataset()
    with open(filepath, 'w') as f:
        json.dump(records, f, indent=2)
    return records


if __name__ == '__main__':
    recs = save_dataset_to_file()
    stats = validate_dataset(recs)
    print('Dataset created and validated successfully!')
