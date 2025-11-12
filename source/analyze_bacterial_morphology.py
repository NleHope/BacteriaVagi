import os
import pandas as pd
import re
import numpy as np
from collections import defaultdict
import json

# Define the classification criteria
criteria = [
  {
    "id": "F0",
    "max_feret": "0.30–0.90",
    "min_feret": "0.30–0.80",
    "aspect_ratio": "< 0.5 (drop debris)",
    "label": "tiny cocci / very short coccobacilli"
  },
  {
    "id": "F1",
    "max_feret": "0.60–1.40",
    "min_feret": "0.35–0.85",
    "aspect_ratio": "1.2–3",
    "label": "small coccobacilli (Gardnerella-like)"
  },
  {
    "id": "F2",
    "max_feret": "1.00–2.20",
    "min_feret": "0.40–0.90",
    "aspect_ratio": "1.5–4",
    "label": "coccobacilli / short rods"
  },
  {
    "id": "F3",
    "max_feret": "1.60–3.20",
    "min_feret": "0.45–1.00",
    "aspect_ratio": "—",
    "label": "short rods (mixed anaerobes)"
  },
  {
    "id": "F4",
    "max_feret": "2.50–5.00",
    "min_feret": "0.50–1.10",
    "aspect_ratio": "2–8",
    "label": "straight/curved rods; start of Lactobacillus"
  },
  {
    "id": "F5",
    "max_feret": "3.50–7.00",
    "min_feret": "0.55–1.20",
    "aspect_ratio": "≥ 4",
    "label": "Lactobacillus dominant; some Mobiluncus"
  },
  {
    "id": "F6",
    "max_feret": "5.00–10.0",
    "min_feret": "0.60–1.30 (rods) or 2.0–6.0 (yeast)",
    "aspect_ratio": "—",
    "label": "very long rods; small yeast clusters/buds"
  },
  {
    "id": "F7",
    "max_feret": "6.00–12.0",
    "min_feret": "0.70–2.50",
    "aspect_ratio": "—",
    "label": "leukocytes lower end; long rods tail"
  },
  {
    "id": "F8",
    "max_feret": "10.0–25.0",
    "min_feret": "2.0–8.0",
    "aspect_ratio": "—",
    "label": "leukocytes; small epithelial fragments"
  },
  {
    "id": "F9",
    "max_feret": "20.0–50.0",
    "min_feret": "5.0–25.0",
    "aspect_ratio": "—",
    "label": "epithelial fragments; parts of clue cells"
  },
  {
    "id": "F10",
    "max_feret": "40.0–120.0",
    "min_feret": "8.0–60.0",
    "aspect_ratio": "—",
    "label": "whole epithelial cells/sheets"
  }
]

# Parse the classification criteria into numerical ranges
def parse_range(range_str):
    """Parse a range string like '0.30–0.90' into min and max values"""
    if range_str == "—":
        return None  # No constraint for this parameter
    
    # Handle special cases
    if range_str.startswith('<'):
        # For ranges like "< 0.5"
        max_val = float(range_str.split(' ')[1].replace('(drop debris)', '').strip())
        return (None, max_val)
    elif range_str.startswith('≥'):
        # For ranges like "≥ 4"
        min_val = float(range_str.split(' ')[1].strip())
        return (min_val, None)
    elif 'or' in range_str:
        # Handle special case for F6 min_feret with two ranges
        # For this implementation, we'll take the wider range
        ranges = range_str.split(' or ')
        range1 = parse_range(ranges[0].strip())
        range2 = parse_range(ranges[1].strip())
        if range1 and range2:
            min_val = min(range1[0] if range1[0] is not None else float('inf'), 
                          range2[0] if range2[0] is not None else float('inf'))
            max_val = max(range1[1] if range1[1] is not None else 0, 
                          range2[1] if range2[1] is not None else 0)
            return (min_val if min_val != float('inf') else None, 
                    max_val if max_val != 0 else None)
    else:
        # For standard ranges like '0.30–0.90' or with descriptions like '0.60–1.30 (rods)'
        parts = range_str.split('–')
        if len(parts) == 2:
            min_val = float(parts[0])
            # Remove any descriptive text in parentheses
            max_val_str = parts[1].split('(')[0].strip()
            max_val = float(max_val_str)
            return (min_val, max_val)
    
    return None  # Failed to parse

# Parse the criteria into easily usable format
parsed_criteria = []
for criterion in criteria:
    parsed = {
        "id": criterion["id"],
        "label": criterion["label"],
        "max_feret": parse_range(criterion["max_feret"]),
        "min_feret": parse_range(criterion["min_feret"]),
        "aspect_ratio": parse_range(criterion["aspect_ratio"])
    }
    parsed_criteria.append(parsed)

def classify_particle(row, criteria=parsed_criteria):
    """Classify a particle based on the given criteria"""
    max_feret = row['feret_max']
    min_feret = row['feret_min']
    aspect_ratio = row['aspect_ratio']
    
    for criterion in criteria:
        # Check max_feret
        if criterion["max_feret"] is not None:
            min_val, max_val = criterion["max_feret"]
            if (min_val is not None and max_feret < min_val) or \
               (max_val is not None and max_feret > max_val):
                continue
        
        # Check min_feret
        if criterion["min_feret"] is not None:
            min_val, max_val = criterion["min_feret"]
            if (min_val is not None and min_feret < min_val) or \
               (max_val is not None and min_feret > max_val):
                continue
        
        # Check aspect_ratio
        if criterion["aspect_ratio"] is not None:
            min_val, max_val = criterion["aspect_ratio"]
            if (min_val is not None and aspect_ratio < min_val) or \
               (max_val is not None and aspect_ratio > max_val):
                continue
        
        # If all checks pass, return this classification
        return criterion["id"]
    
    return "unclassified"  # No classification matched

def process_csv_file(file_path):
    """Process a single CSV file and return counts of each classification"""
    try:
        df = pd.read_csv(file_path)
        
        # Ensure required columns exist
        required_columns = ['feret_max', 'feret_min', 'aspect_ratio']
        if not all(col in df.columns for col in required_columns):
            print(f"Missing required columns in {file_path}")
            return {}
        
        # Apply classification to each row
        df['classification'] = df.apply(classify_particle, axis=1)
        
        # Count occurrences of each classification
        counts = df['classification'].value_counts().to_dict()
        
        # Ensure all classification IDs are represented
        for criterion in criteria:
            class_id = criterion["id"]
            if class_id not in counts:
                counts[class_id] = 0
        
        return counts
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return {}

def extract_patient_id(filename):
    """Extract patient ID from filename like 'DELFINO 1~C.9.csv'"""
    match = re.match(r'DELFINO (\d+)~C\.\d+\.csv', filename)
    if match:
        return match.group(1)
    return None

def process_all_csv_files(directory):
    """Process all DELFINO CSV files in the given directory"""
    patient_results = defaultdict(lambda: defaultdict(int))
    
    # Get all CSV files
    for filename in os.listdir(directory):
        if re.match(r'DELFINO \d+~C\.\d+\.csv', filename):
            file_path = os.path.join(directory, filename)
            patient_id = extract_patient_id(filename)
            
            if patient_id:
                counts = process_csv_file(file_path)
                
                # Add counts to patient's totals
                for class_id, count in counts.items():
                    patient_results[patient_id][class_id] += count
    
    return patient_results

def generate_summary(patient_results, criteria):
    """Generate a summary of the classification results"""
    # Convert to regular dict for easier handling
    results_dict = {patient: dict(classes) for patient, classes in patient_results.items()}
    
    # Create a mapping from class ID to label
    id_to_label = {c["id"]: c["label"] for c in criteria}
    
    # Generate summary with totals and percentages
    summary = {}
    for patient, classes in results_dict.items():
        total_particles = sum(classes.values())
        class_details = {}
        
        for class_id, count in classes.items():
            if class_id != "unclassified":
                percentage = (count / total_particles * 100) if total_particles > 0 else 0
                class_details[class_id] = {
                    "count": count,
                    "percentage": round(percentage, 2),
                    "label": id_to_label.get(class_id, "Unknown")
                }
        
        summary[f"Patient {patient}"] = {
            "total_particles": total_particles,
            "classified_particles": total_particles - classes.get("unclassified", 0),
            "unclassified_particles": classes.get("unclassified", 0),
            "classifications": class_details
        }
    
    return summary

if __name__ == "__main__":
    csv_directory = "./csv_result"  # Directory containing the CSV files
    patient_results = process_all_csv_files(csv_directory)
    
    # Generate and print summary
    summary = generate_summary(patient_results, criteria)
    print(json.dumps(summary, indent=2))
    
    # Save results to file
    with open("bacterial_classification_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print("\nResults saved to bacterial_classification_results.json")
    
    # Also create a CSV summary for easier analysis
    csv_rows = []
    header = ["Patient"] + [f"{c['id']} ({c['label']})" for c in criteria] + ["Unclassified", "Total"]
    
    for patient, data in summary.items():
        row = [patient]
        for criterion in criteria:
            class_id = criterion["id"]
            count = data["classifications"].get(class_id, {}).get("count", 0)
            row.append(count)
        
        row.append(data["unclassified_particles"])
        row.append(data["total_particles"])
        csv_rows.append(row)
    
    # Convert to DataFrame and save
    summary_df = pd.DataFrame(csv_rows, columns=header)
    summary_df.to_csv("bacterial_classification_summary.csv", index=False)
    print("Summary CSV saved to bacterial_classification_summary.csv")