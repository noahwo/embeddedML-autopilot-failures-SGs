import argparse
import json
import os
from collections import Counter

import pandas as pd

# -----------------------------
# Taxonomy mapping (Meta -> Group)
# -----------------------------
TAXONOMY_GROUPS = {
    "Specification Parsing Failure": "Specification & Prompt Errors",
    "Prompt Handling/Format Error": "Specification & Prompt Errors",
    "Prompt Execution Error": "LLM Execution & Backend",
    "LLM Runtime/Backend Error": "LLM Execution & Backend",
    
    # Detailed Code Generation subcategories
    "Code Validation Failure": "Code Generation",
    "Remote Execution Error": "LLM Runtime/Backend Error", 
    "Script Generation Error": "Code Generation",
    "Runtime Exception Error": "LLM Runtime/Backend Error",
    "Process Management Error": "LLM Runtime/Backend Error",
    "Code Generation Timeout": "LLM Runtime/Backend Error",
    "General Code Generation Failure": "Code Generation",
    
    "Syntax Error in Generated Code": "Code Generation",
    "Include/Import Error": "Code Generation",
    "Missing Utility Function": "Code Generation",
    "Missing/Incorrect Libraries": "Libraries & APIs",
    "Symbol/Class API Issues": "Libraries & APIs",
    
    # Detailed TensorFlow Lite subcategories
    "TensorFlow Lite Type Error": "TensorFlow Lite",
    "TensorFlow Lite Shape Error": "TensorFlow Lite", 
    "TensorFlow Lite API Error": "TensorFlow Lite",
    "TensorFlow Lite Setup Error": "TensorFlow Lite",
    "General TensorFlow Lite Error": "TensorFlow Lite",
    
    "Invalid Custom TensorFlow Usage": "TensorFlow Lite",
    "Missing Main Functions": "TensorFlow Lite",
    
    "Do not Count": "Ignored",
    "LLM Inference": "Ignored",
    "Remote Execution Failure Announcement": "Ignored",
    "Uncategorized": "Uncategorized"
}


EXTENDED_RULES = [
    # (pattern, extended_category, base_meta) -- patterns are lowercase substrings looked for in combined text
    ("Remote execution failed with exit code", "Remote Execution Failure Announcement", "Do not Count"),
    ("cannot set tensor: got value of type", "TFLite Tensor Type Mismatch", "Invalid TensorFlow Lite Usage"),
    ("cannot set tensor: dimension mismatch", "TFLite Tensor Shape Mismatch", "Invalid TensorFlow Lite Usage"),
    ("cannot set tensor: got value of type", "TFLite Tensor Type Mismatch", "Invalid TensorFlow Lite Usage"),  # duplicate guard
    ("dimension mismatch", "TFLite Tensor Shape Mismatch", "Invalid TensorFlow Lite Usage"),
    ("tensor_arena_size", "TFLite Arena Size Issue", "Invalid TensorFlow Lite Usage"),
    ("'tflite' is not a namespace-name", "TFLite Namespace Missing", "Invalid TensorFlow Lite Usage"),
    ("'tflite' has not been declared", "TFLite Namespace Missing", "Invalid TensorFlow Lite Usage"),
    ("'micromutableopresolver' in namespace 'tflite'", "TFLite Resolver API Issue", "Invalid TensorFlow Lite Usage"),
    ("no module named 'ai_edge_lite'", "Missing ai_edge_lite Module", "Missing/Incorrect Libraries"),
    ("name 'cv2' is not defined", "Missing OpenCV Import", "Missing/Incorrect Libraries"),
    ("cannot identify image file", "Invalid Image Input", "Code Generation Failure"),
    ("unidentifiedimageerror", "Invalid Image Input", "Code Generation Failure"),
    ("truth value of an array with more than one element is ambiguous", "NumPy Boolean Ambiguity", "Code Generation Failure"),
    ("only integer scalar arrays can be converted to a scalar index", "NumPy Indexing Error", "Code Generation Failure"),
    ("string indices must be integers", "Wrong Data Structure Access", "Code Generation Failure"),
    ("not a valid code block", "Output Format Violation", "Prompt Handling/Format Error"),
    ("syntaxerror:", "Python Syntax Error", "Syntax Error in Generated Code"),
    ("indentationerror:", "Python Indentation Error", "Syntax Error in Generated Code"),
    ("undefined reference to `setup'", "Missing setup() Function", "Missing Main Functions"),
    ("undefined reference to `loop'", "Missing loop() Function", "Missing Main Functions"),
    ("attempt" , "ignored", "Do not Count"),
]


def classify_error(message: str, traceback: str = "") -> tuple[str, str]:
    """Return (meta_category, extended_category) based on base taxonomy plus adaptive extensions."""
    combined = (message or "") + "\n" + (traceback or "")
    msg = combined.lower()

    # Helpful extraction of last traceback line if present
    tail_line = ""
    if "traceback" in msg:
        lines = [l for l in message.split('\n') if l.strip()]
        for line in reversed(lines):
            low = line.lower()
            if any(tok in low for tok in ["error", "exception"]):
                tail_line = low
                break
    txt = tail_line or msg

    # Core error categories with detailed subcategorization
    
    # TensorFlow Lite detailed subcategorization
    if "cannot set tensor" in txt:
        if "got value of type" in txt and ("float32" in txt or "uint8" in txt):
            meta = "TensorFlow Lite Type Error"
        elif "dimension mismatch" in txt:
            meta = "TensorFlow Lite Shape Error"
        else:
            meta = "General TensorFlow Lite Error"
    elif "tensor_arena" in txt or "tensor_arena_size" in txt:
        meta = "TensorFlow Lite Setup Error"
    elif "'tflite' is not a namespace-name" in msg or "'tflite' has not been declared" in msg:
        meta = "TensorFlow Lite Setup Error"
    elif "interpreter" in msg and "tflite" in msg:
        meta = "TensorFlow Lite API Error"
    elif "tensorflow::" in msg and ("interpreter" in msg or "microtensorarena" in msg):
        meta = "Invalid Custom TensorFlow Usage"
    
    # Code Generation detailed subcategorization  
    elif "attempt" in msg and "failed validation" in msg:
        if "cannot set tensor" in msg or "tensor" in msg:
            meta = "TensorFlow Lite Type Error"
        else:
            meta = "Code Validation Failure"
    elif "remote execution failed" in msg or "❌ remote execution failed" in msg:
        meta = "Do not Count"
    elif "failed to generate valid python sketch" in txt or "failed to generate valid code" in msg:
        meta = "Script Generation Error"
    elif "unexpected error during generation" in msg:
        meta = "Script Generation Error"
    elif "timeout" in msg or "killed" in msg:
        meta = "Code Generation Timeout"
    elif "exit code" in msg and ("1" in msg or "2" in msg):
        meta = "Process Management Error"
    elif "runtime error" in msg or "execution error" in msg:
        meta = "Runtime Exception Error"
    elif "cannot identify image file" in txt or "unidentifiedimageerror" in txt:
        meta = "Runtime Exception Error"
    elif "truth value of an array with more than one element is ambiguous" in txt:
        meta = "Runtime Exception Error"
    elif "only integer scalar arrays can be converted to a scalar index" in txt:
        meta = "Runtime Exception Error"
    elif "string indices must be integers" in txt:
        meta = "Runtime Exception Error"
    elif "generation failed" in msg or "sketch generation failed" in msg:
        meta = "Script Generation Error"
    elif "code generation process failed" in msg:
        meta = "Script Generation Error"
    
    # Libraries and APIs
    elif "no module named" in txt or "modulenotfounderror" in txt:
        meta = "Missing/Incorrect Libraries"
    elif "nameerror" in txt and (" not defined" in txt or "is not defined" in txt):
        if any(sym in txt for sym in ["preprocess_frame", "preprocess_video", "load_image", "loadbinaryfile"]):
            meta = "Missing Utility Function"
        else:
            meta = "Missing/Incorrect Libraries"
    elif "not a directory" in txt or "filenotfounderror" in txt:
        meta = "Missing/Incorrect Libraries"
    elif "no such file or directory" in msg or "not found" in msg:
        meta = "Missing/Incorrect Libraries"
    elif "does not name a type" in msg or "has no member named" in msg:
        if "tflite" in msg or "tensorflow" in msg:
            meta = "TensorFlow Lite API Error"
        else:
            meta = "Symbol/Class API Issues"
    
    # Prompt and format handling
    elif "not a valid code block" in txt:
        meta = "Prompt Handling/Format Error"
    elif "unsupported output format" in msg or "no code blocks found" in msg:
        meta = "Prompt Handling/Format Error"
    elif "failed to parse application specifications" in msg or "failed to generate valid application specifications" in msg:
        meta = "Specification Parsing Failure"
    
    # LLM Backend
    elif "serviceunavailableerror" in msg or "connection refused" in msg or "ollama error occurred" in msg or "api connection error" in msg:
        meta = "Do not Count"
    elif "exception caught in prompting attempt" in msg:
        meta = "Prompt Execution Error"
    
    # Hardware/System specific
    elif "undefined reference to `setup'" in msg or "undefined reference to `loop'" in msg:
        meta = "Missing Main Functions"
    elif any(p in msg for p in [" stray ", "conflicting declaration", "expected primary-expression", "expected unqualified-id"]):
        meta = "Syntax Error in Generated Code"
    elif "was not declared in this scope" in msg and (
        "tcs34725" in msg or "integrationtime" in msg or "hardware" in msg or "sensor" in msg
    ):
        meta = "Sensor/Hardware Constant Not Declared"
    elif "tensor_arena_size" in msg or "tensor_arena" in msg:
        meta = "Invalid TensorFlow Lite Usage"
    elif any(x in msg for x in ["in function `main'", "in function 'void setup()'", "in function 'int error_reporter_printf"]):
        meta = "Code Generation Failure"
    elif "in file included from" in msg:
        meta = "Include/Import Error"
    elif "loadbinaryfile" in msg and "not declared in this scope" in msg:
        meta = "Missing Utility Function"
    elif "'tflite' is not a namespace-name" in msg or "'tflite' has not been declared" in msg or "'micromutableopresolver' in namespace 'tflite'" in msg:
        meta = "Invalid TensorFlow Lite Usage"

    # Ignore user actions and system warnings
    elif "keyboard interrupt received" in msg:
        meta = "Do not Count"
    elif "[stderr]" in msg and ("gdk-critical" in msg or "gtk-warning" in msg or "locale not supported" in msg):
        meta = "Do not Count"
     
    else:
        meta = "Uncategorized"

    # Extended category resolution (only if meta identified or to help refine meta when still Uncategorized)
    extended = None
    for pattern, ext_cat, ext_base in EXTENDED_RULES:
        if pattern in msg:
            # If meta was Uncategorized, adopt ext_base as meta
            if meta == "Uncategorized":
                meta = ext_base
            extended = ext_cat
            break
    if not extended:
        if meta == "Uncategorized":
            extended = "Uncategorized"
        else:
            extended = f"General {meta}"
    return meta, extended


def process_file(input_path):
    with open(input_path, "r") as f:
        errors = json.load(f)
    filtered = [e for e in errors if e.get("timestamp", "").lower() != "unknown"]
    classified = [classify_error(e.get("message", ""), e.get("traceback", "")) for e in filtered]
    meta_list = [m for m, _ in classified]
    extended_list = [x for _, x in classified]
    freq_meta = Counter(meta_list)
    freq_ext = Counter(extended_list)
    rows = [
        {"Meta-Category": cat, "Group": TAXONOMY_GROUPS.get(cat, "Uncategorized"), "Frequency": count}
        for cat, count in freq_meta.items()
    ]
    ext_rows = [
        {"Extended-Category": cat, "Frequency": count}
        for cat, count in freq_ext.items()
    ]
    input_base = os.path.splitext(os.path.basename(input_path))[0]
    csv_out = f"data/parsed_errors/{input_base}_summary.csv"
    cleaned_json_out = f"data/parsed_errors/{input_base}_cleaned.json"
    os.makedirs(os.path.dirname(csv_out), exist_ok=True)
    if rows:
        df_meta = pd.DataFrame(rows).sort_values(by="Frequency", ascending=False)
    else:
        df_meta = pd.DataFrame(columns=["Meta-Category", "Group", "Frequency"])
    if ext_rows:
        df_ext = pd.DataFrame(ext_rows).sort_values(by="Frequency", ascending=False)
    else:
        df_ext = pd.DataFrame(columns=["Extended-Category", "Frequency"])
    df_meta.to_csv(csv_out, index=False)
    ext_csv_out = f"data/parsed_errors/{input_base}_extended_summary.csv"
    df_ext.to_csv(ext_csv_out, index=False)
    with open(cleaned_json_out, "w") as f:
        json.dump(filtered, f, indent=2)
    print(f"✔ Done!\n→ Summary CSV: {csv_out}\n→ Extended Summary: {ext_csv_out}\n→ Cleaned JSON: {cleaned_json_out}")

def process_directory(dir_path):
    for root, _, files in os.walk(dir_path):
        for file in files:
            if file.endswith('.json'):
                file_path = os.path.join(root, file)
                print(f"Processing {file_path} ...")
                try:
                    process_file(file_path)
                except Exception as e:
                    print(f"Error processing {file_path}: {e}")

def generate_overall_frequency_report(output_dir="data/parsed_errors"):
    """Generate an overall frequency report by aggregating all individual summaries."""
    print("\n" + "="*60)
    print("GENERATING OVERALL FREQUENCY REPORT")
    print("="*60)
    
    overall_meta = Counter()
    overall_extended = Counter()
    overall_refined = Counter()
    file_count = 0
    
    # Collect data from all summary files
    if not os.path.exists(output_dir):
        print(f"Output directory {output_dir} does not exist.")
        return
    
    for filename in os.listdir(output_dir):
        if filename.endswith('_summary.csv') and not filename.endswith('_refined_summary.csv') and not filename.endswith('_extended_summary.csv'):
            try:
                df = pd.read_csv(os.path.join(output_dir, filename))
                if 'Meta-Category' in df.columns:
                    for _, row in df.iterrows():
                        overall_meta[row['Meta-Category']] += row['Frequency']
                    file_count += 1
            except Exception as e:
                print(f"Error reading {filename}: {e}")
                
        elif filename.endswith('_extended_summary.csv'):
            try:
                df = pd.read_csv(os.path.join(output_dir, filename))
                if 'Extended-Category' in df.columns:
                    for _, row in df.iterrows():
                        overall_extended[row['Extended-Category']] += row['Frequency']
            except Exception as e:
                print(f"Error reading {filename}: {e}")
                
        elif filename.endswith('_refined_summary.csv'):
            try:
                df = pd.read_csv(os.path.join(output_dir, filename))
                if 'Refined-Category' in df.columns:
                    for _, row in df.iterrows():
                        overall_refined[row['Refined-Category']] += row['Frequency']
            except Exception as e:
                print(f"Error reading {filename}: {e}")
    
    if file_count == 0:
        print("No summary files found. Please run classification first.")
        return
    
    # Use refined categories if available, otherwise fall back to meta categories
    if overall_refined:
        primary_categories = overall_refined
        category_name = "Refined Categories"
        total_errors = sum(overall_refined.values())
    else:
        primary_categories = overall_meta
        category_name = "Meta Categories" 
        total_errors = sum(overall_meta.values())
    
    # Generate overall frequency report
    overall_path = os.path.join(output_dir, "overall_frequency_report.csv")
    rows = []
    for category, count in primary_categories.most_common():
        percentage = (count / total_errors * 100) if total_errors > 0 else 0
        
        # Try to get group information
        if category in TAXONOMY_GROUPS:
            group = TAXONOMY_GROUPS[category]
        else:
            # For refined categories, try to map back
            group = "Unknown"
            for base_cat, group_name in TAXONOMY_GROUPS.items():
                if category in [base_cat] or any(keyword in category.lower() for keyword in base_cat.lower().split()):
                    group = group_name
                    break
        
        rows.append({
            "Category": category,
            "Group": group,
            "Frequency": count,
            "Percentage": round(percentage, 2)
        })
    
    df_overall = pd.DataFrame(rows)
    df_overall.to_csv(overall_path, index=False)
    
    # Generate separate reports if we have different types
    if overall_meta:
        overall_meta_path = os.path.join(output_dir, "overall_meta_frequency.csv")
        meta_rows = []
        total_meta = sum(overall_meta.values())
        for category, count in overall_meta.most_common():
            percentage = (count / total_meta * 100) if total_meta > 0 else 0
            group = TAXONOMY_GROUPS.get(category, "Uncategorized")
            meta_rows.append({
                "Meta-Category": category,
                "Group": group, 
                "Frequency": count,
                "Percentage": round(percentage, 2)
            })
        df_meta_overall = pd.DataFrame(meta_rows)
        df_meta_overall.to_csv(overall_meta_path, index=False)
    
    if overall_extended:
        overall_extended_path = os.path.join(output_dir, "overall_extended_frequency.csv")
        extended_rows = []
        total_extended = sum(overall_extended.values())
        for category, count in overall_extended.most_common():
            percentage = (count / total_extended * 100) if total_extended > 0 else 0
            extended_rows.append({
                "Extended-Category": category,
                "Frequency": count,
                "Percentage": round(percentage, 2)
            })
        df_extended_overall = pd.DataFrame(extended_rows)
        df_extended_overall.to_csv(overall_extended_path, index=False)
    
    if overall_refined:
        overall_refined_path = os.path.join(output_dir, "overall_refined_frequency.csv")
        refined_rows = []
        total_refined = sum(overall_refined.values())
        for category, count in overall_refined.most_common():
            percentage = (count / total_refined * 100) if total_refined > 0 else 0
            refined_rows.append({
                "Refined-Category": category,
                "Frequency": count,
                "Percentage": round(percentage, 2)
            })
        df_refined_overall = pd.DataFrame(refined_rows)
        df_refined_overall.to_csv(overall_refined_path, index=False)
    
    # Print summary to console
    print(f"\nProcessed {file_count} summary files")
    print(f"Total classified errors: {total_errors:,}")
    
    # Determine what to show based on available data
    if overall_refined:
        print(f"\nTOP 15 REFINED CATEGORIES:")
        print("-" * 60)
        for category, count in overall_refined.most_common(15):
            percentage = (count / total_errors * 100) if total_errors > 0 else 0
            print(f"{count:>6,} ({percentage:>5.1f}%) {category}")
            
        # Show subcategory breakdown for refined categories
        print(f"\nSUBCATEGORY BREAKDOWN:")
        print("-" * 60)
        
        # Group refined categories by their base categories
        subcategory_groups = {}
        for refined_cat, refined_count in overall_refined.most_common():
            # Map refined category to base category
            base_category = None
            
            if "generation" in refined_cat.lower() and "failed" in refined_cat.lower():
                base_category = "Code Generation Failures"
            elif "tflite" in refined_cat.lower() or "tensorflow" in refined_cat.lower():
                base_category = "TensorFlow Lite Issues"
            elif "validation" in refined_cat.lower():
                base_category = "Code Validation Failures"
            elif "remote" in refined_cat.lower() or "execution" in refined_cat.lower():
                base_category = "Remote Execution Errors"
            elif "import" in refined_cat.lower() or "library" in refined_cat.lower():
                base_category = "Library/Import Issues"
 
            else:
                base_category = "Other Issues"
            
            if base_category not in subcategory_groups:
                subcategory_groups[base_category] = []
            subcategory_groups[base_category].append((refined_cat, refined_count))
        
        # Display grouped subcategories
        for base_cat in sorted(subcategory_groups.keys()):
            subcats = subcategory_groups[base_cat]
            total_base = sum(count for _, count in subcats)
            base_percentage = (total_base / total_errors * 100) if total_errors > 0 else 0
            
            print(f"\n{base_cat} - Total: {total_base:,} ({base_percentage:.1f}%)")
            for subcat, count in sorted(subcats, key=lambda x: -x[1]):
                sub_percentage = (count / total_errors * 100) if total_errors > 0 else 0
                print(f"  └─ {count:>5,} ({sub_percentage:>4.1f}%) {subcat}")
    
    if overall_meta:
        print(f"\nTOP 10 META CATEGORIES:")
        print("-" * 50)
        for category, count in overall_meta.most_common(10):
            percentage = (count / sum(overall_meta.values()) * 100) if overall_meta else 0
            group = TAXONOMY_GROUPS.get(category, "Uncategorized")
            print(f"{count:>6,} ({percentage:>5.1f}%) {category} [{group}]")
    
    if overall_extended:
        print(f"\nTOP 10 EXTENDED CATEGORIES:")
        print("-" * 50)
        for category, count in overall_extended.most_common(10):
            percentage = (count / sum(overall_extended.values()) * 100) if overall_extended else 0
            print(f"{count:>6,} ({percentage:>5.1f}%) {category}")
    
    # Group analysis using the primary categories
    print(f"\nGROUP ANALYSIS:")
    print("-" * 50)
    group_totals = Counter()
    
    if overall_refined:
        # For refined categories, we need to map them to groups differently
        for category, count in overall_refined.items():
            if "generation" in category.lower() and "failed" in category.lower():
                group_totals["Code Generation"] += count
            elif "tflite" in category.lower() or "tensorflow" in category.lower():
                group_totals["TensorFlow Lite"] += count
            elif "validation" in category.lower() or "execution" in category.lower():
                group_totals["Code Validation & Execution"] += count
            elif "hardware" in category.lower() or "cuda" in category.lower():
                group_totals["System & Infrastructure"] += count
            elif "import" in category.lower() or "library" in category.lower():
                group_totals["Libraries & APIs"] += count
            else:
                group_totals["Other"] += count
    else:
        for category, count in overall_meta.items():
            group = TAXONOMY_GROUPS.get(category, "Uncategorized")
            group_totals[group] += count
    
    for group, count in group_totals.most_common():
        percentage = (count / total_errors * 100) if total_errors > 0 else 0
        print(f"{count:>6,} ({percentage:>5.1f}%) {group}")
    
    print(f"\n✔ Overall frequency reports saved:")
    print(f"→ Main report: {overall_path}")
    if overall_meta:
        print(f"→ Meta categories: {overall_meta_path}")
    if overall_extended:
        print(f"→ Extended categories: {overall_extended_path}")
    if overall_refined:
        print(f"→ Refined categories: {overall_refined_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="""
Classify error logs by category. Accepts a JSON file or a directory containing JSON files.

USAGE EXAMPLES:
  python classify_errors.py data.json              # Process single file
  python classify_errors.py data/json/             # Process directory  
  python classify_errors.py --overall-frequency    # Generate frequency report
  python classify_errors.py data/json/ -f          # Process directory + frequency report

The script automatically generates:
- Individual summary CSV files for each input
- Extended category breakdowns
- Cleaned JSON files (removes unknown timestamps)
- Overall frequency analysis (when processing directories or using -f flag)
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", nargs='?', help="Path to input JSON file or directory")
    parser.add_argument("--overall-frequency", "-f", action="store_true", 
                       help="Generate overall frequency report from existing summaries")
    args = parser.parse_args()

    if args.overall_frequency:
        generate_overall_frequency_report()
    elif args.input and os.path.isfile(args.input):
        process_file(args.input)
    elif args.input and os.path.isdir(args.input):
        process_directory(args.input)
        print("\n" + "="*60)
        print("PROCESSING COMPLETE - Generating overall frequency report...")
        generate_overall_frequency_report()
    elif args.input:
        print(f"Input path {args.input} is not a valid file or directory.")
    else:
        print("Please provide an input file/directory or use --overall-frequency flag.")
        print("Use --help for usage examples.")    