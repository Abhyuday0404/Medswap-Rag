"""
csv_json_parser.py
Loads and normalises medicine data from CSV and JSON files.

Specifically handles:
  - A_Z_medicines_dataset_of_India.csv
  - Extensive_A_Z_medicines_dataset_of_India.csv
  - Jan Aushadhi product PDFs (handled via pdf_parser.py)
  - Generic fallback for other CSVs/JSONs via FIELD_ALIASES

Column reference for Indian medicine CSVs:
  id, name, price(₹), Is_discontinued, manufacturer_name, type,
  pack_size_label, short_composition1, short_composition2,
  [Extensive only]: substitute0-4, Consolidated_Side_Effects,
                    use0-4, Chemical Class, Therapeutic Class, Action Class
"""

import json
import re
import pandas as pd
from pathlib import Path


# ── Field alias map ───────────────────────────────────────────────────────────
# Maps our target field → possible column names from various sources.
# All matching is case-insensitive and whitespace-stripped.

FIELD_ALIASES: dict[str, list[str]] = {
    "medicine_name": [
        "medicine_name", "name", "drug_name", "product_name",
        "brand_name", "medicine", "drug", "product", "title",
        "generic name",  # Jan Aushadhi PDF parsed columns
    ],
    "active_ingredients": [
        # Indian medicine CSVs — primary composition columns
        "short_composition1",
        # Standard aliases
        "active_ingredients", "active_ingredient", "active",
        "ingredients", "composition", "salt", "salts",
        "generic_name", "generic", "api",
    ],
    "active_ingredients_2": [
        # Second composition column in Indian CSVs — merged at parse time
        "short_composition2",
    ],
    "inactive_ingredients": [
        "inactive_ingredients", "inactive_ingredient", "excipients",
        "inactive", "other_ingredients", "non_active",
    ],
    "drug_class": [
        "drug_class", "drug_category", "class", "category",
        "pharmacological_class", "atc_class", "atc_code",
        "chemical class", "action class",
    ],
    "therapeutic_use": [
        "therapeutic_use", "indication", "indications",
        "therapeutic_indication", "use", "purpose", "treats",
        "therapeutic class",
        "use0",   # Extensive CSV uses use0, use1, use2 ...
    ],
    "therapeutic_use_2": ["use1"],
    "therapeutic_use_3": ["use2"],
    "dosage_forms": [
        "dosage_forms", "dosage_form", "form", "forms",
        "formulation", "route", "route_of_administration",
        "pack_size_label",  # Indian CSVs: "10's", "30 ml", etc.
        "type",             # Indian CSVs: "allopathy"
    ],
    "contraindications": [
        "contraindications", "contraindication", "warnings",
        "do_not_use", "avoid_if",
        "consolidated_side_effects",   # Extensive CSV
    ],
    "manufacturer": [
        "manufacturer", "company", "made_by", "produced_by",
        "marketed_by", "marketer",
        "manufacturer_name",           # Indian CSVs
    ],
    "dosage_strength": [
        "dosage_strength", "strength", "dose", "dosage",
        "concentration", "potency",
    ],
    "price": [
        "price(₹)", "price", "mrp", "mrp(in rs.)", "cost",
    ],
    "is_discontinued": [
        "is_discontinued", "discontinued",
    ],
    "substitute_0": ["substitute0"],
    "substitute_1": ["substitute1"],
    "substitute_2": ["substitute2"],
    "substitute_3": ["substitute3"],
    "substitute_4": ["substitute4"],
}


# ── Column finder ─────────────────────────────────────────────────────────────

def _find_column(df_columns: list[str], field: str) -> str | None:
    """Return actual column name matching a target field alias (case-insensitive)."""
    lower_cols = {c.lower().strip(): c for c in df_columns}
    for alias in FIELD_ALIASES.get(field, []):
        if alias.lower() in lower_cols:
            return lower_cols[alias.lower()]
    return None


# ── Value cleaners ────────────────────────────────────────────────────────────

def _clean_str(val) -> str:
    """Return a clean string or empty string."""
    if val is None:
        return ""
    s = str(val).strip()
    return "" if s.lower() in ("nan", "none", "") else s


def _clean_list_from_str(val) -> list[str]:
    """
    Convert a single value to a list of strings.
    Handles comma-separated strings, JSON arrays, and single values.
    """
    s = _clean_str(val)
    if not s:
        return []
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            return [_clean_str(v) for v in parsed if _clean_str(v)]
        except json.JSONDecodeError:
            pass
    return [v.strip() for v in s.split(",") if v.strip()]


def _extract_active_ingredient_name(composition_str: str) -> str:
    """
    From a composition string like 'Paracetamol 500mg' or 'Ibuprofen 400 mg',
    extract just the ingredient name in lowercase.
    e.g. 'Paracetamol 500mg' → 'paracetamol'
    """
    if not composition_str:
        return ""
    # Remove dosage (numbers + units) from end of string
    cleaned = re.sub(
        r"\s*\d+(\.\d+)?\s*(mg|mcg|g|ml|iu|%|w/w|w/v|mmol|meq|units?|lakh|million|billion|kcal|kj|ug|ng|pg|mmhg|miu|pmol|nmol|umol|mmol|liter|litre|l)\b.*$",
        "", composition_str, flags=re.IGNORECASE
    ).strip()
    return cleaned.lower() if cleaned else composition_str.lower()


def _parse_composition_to_ingredients(comp1: str, comp2: str) -> list[str]:
    """
    Parse short_composition1 and short_composition2 into a clean list of
    lowercase active ingredient names (without dosage).

    Examples:
      comp1='Paracetamol 500mg', comp2=''         → ['paracetamol']
      comp1='Amoxycillin 500mg', comp2='Clavulanic Acid 125mg' → ['amoxycillin', 'clavulanic acid']
      comp1='Ibuprofen 400mg+Paracetamol 325mg', comp2='' → ['ibuprofen', 'paracetamol']
    """
    ingredients = []

    for comp in [comp1, comp2]:
        comp = _clean_str(comp)
        if not comp:
            continue
        # Handle '+' separated compositions within a single field
        parts = re.split(r"\+|&amp;", comp)
        for part in parts:
            name = _extract_active_ingredient_name(part.strip())
            if name and name not in ingredients:
                ingredients.append(name)

    return ingredients


def _parse_therapeutic_use(use0: str, use1: str, use2: str) -> str:
    """Combine multiple use fields into a single readable string."""
    uses = [_clean_str(u) for u in [use0, use1, use2] if _clean_str(u)]
    return "; ".join(uses) if uses else ""


def _parse_substitutes(row_dict: dict, columns: list[str]) -> list[str]:
    """Extract substitute0–substitute4 into a list."""
    subs = []
    for field in ["substitute_0", "substitute_1", "substitute_2", "substitute_3", "substitute_4"]:
        col = _find_column(columns, field)
        if col:
            val = _clean_str(row_dict.get(col, ""))
            if val and val not in subs:
                subs.append(val)
    return subs


# ── Core row parser ───────────────────────────────────────────────────────────

def _row_to_raw_dict(row: pd.Series, columns: list[str], source_file: str, source_type: str) -> dict:
    """
    Map a DataFrame row to a unified raw dict using field aliases.
    Handles merging of comp1+comp2, use0+use1+use2, and substitutes.
    """

    def get(field: str) -> str:
        col = _find_column(columns, field)
        return _clean_str(row[col]) if col else ""

    # ── Name ──────────────────────────────────────────────────────────────────
    name = get("medicine_name")

    # ── Active ingredients (critical: direct map from composition columns) ────
    comp1 = get("active_ingredients")    # short_composition1 or equivalent
    comp2 = get("active_ingredients_2")  # short_composition2

    active_ingredients = _parse_composition_to_ingredients(comp1, comp2)

    # Raw composition string preserved for embedding text
    composition_raw = " + ".join(filter(None, [comp1, comp2]))

    # ── Therapeutic use ───────────────────────────────────────────────────────
    use0 = get("therapeutic_use")
    use1_col = _find_column(columns, "therapeutic_use_2")
    use2_col = _find_column(columns, "therapeutic_use_3")
    use1 = _clean_str(row[use1_col]) if use1_col else ""
    use2 = _clean_str(row[use2_col]) if use2_col else ""
    therapeutic_use = _parse_therapeutic_use(use0, use1, use2)

    # ── Other fields ──────────────────────────────────────────────────────────
    manufacturer    = get("manufacturer")
    drug_class      = get("drug_class") or get("therapeutic_use")  # fallback
    dosage_forms    = _clean_list_from_str(get("dosage_forms"))
    dosage_strength = get("dosage_strength")
    contraindications = get("contraindications")
    price           = get("price")
    is_discontinued = get("is_discontinued")

    # ── Substitutes (Extensive CSV only) ──────────────────────────────────────
    substitutes = _parse_substitutes(dict(zip(columns, row)), columns)

    # ── Raw text for semantic embedding ───────────────────────────────────────
    raw_text = (
        f"Medicine: {name}. "
        f"Composition: {composition_raw}. "
        f"Used for: {therapeutic_use}. "
        f"Class: {drug_class}. "
        f"Manufacturer: {manufacturer}."
    )

    return {
        "medicine_name":     name,
        "brand_names":       [],         # not in these CSVs
        "active_ingredients": active_ingredients,
        "inactive_ingredients": [],
        "drug_class":        drug_class,
        "therapeutic_use":   therapeutic_use,
        "dosage_forms":      dosage_forms,
        "dosage_strength":   dosage_strength,
        "contraindications": contraindications,
        "manufacturer":      manufacturer,
        "price":             price,
        "is_discontinued":   is_discontinued,
        "substitutes":       substitutes,
        "source_file":       source_file,
        "source_type":       source_type,
        "raw_text":          raw_text,
    }


# ── Public loaders ────────────────────────────────────────────────────────────

def load_csv(file_path: str) -> list[dict]:
    """
    Load a CSV file and return a list of raw medicine dicts.

    Args:
        file_path: Path to the CSV file.

    Returns:
        List of raw dicts, one per medicine row.
        Discontinued medicines are skipped automatically.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {file_path}")

    df = pd.read_csv(str(path), dtype=str, keep_default_na=False)
    df.columns = df.columns.str.strip()
    columns = list(df.columns)

    print(f"[INFO] Loaded CSV: {path.name} | {len(df)} rows | Columns: {columns}")

    # Skip discontinued medicines
    disc_col = _find_column(columns, "is_discontinued")
    if disc_col:
        before = len(df)
        df = df[df[disc_col].str.strip().str.lower() != "true"]
        skipped = before - len(df)
        if skipped:
            print(f"[INFO] Skipped {skipped} discontinued medicines")

    results = []
    for _, row in df.iterrows():
        raw = _row_to_raw_dict(row, columns, path.name, "csv")
        if raw["medicine_name"]:  # skip rows with no name
            results.append(raw)

    print(f"[OK] Parsed {len(results)} valid records from {path.name}")
    return results


def load_json(file_path: str) -> list[dict]:
    """
    Load a JSON file and return raw medicine dicts.

    Args:
        file_path: Path to the JSON file.

    Returns:
        List of raw dicts.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"JSON not found: {file_path}")

    with open(str(path), "r", encoding="utf-8") as f:
        data = json.load(f)

    # Normalise to list
    if isinstance(data, dict):
        for v in data.values():
            if isinstance(v, list):
                data = v
                break
        else:
            data = [data]

    df = pd.DataFrame(data).astype(str)
    df.replace("nan", "", inplace=True)
    columns = list(df.columns)
    print(f"[INFO] Loaded JSON: {path.name} | {len(df)} rows | Columns: {columns}")

    results = []
    for _, row in df.iterrows():
        raw = _row_to_raw_dict(row, columns, path.name, "json")
        if raw["medicine_name"]:
            results.append(raw)

    print(f"[OK] Parsed {len(results)} valid records from {path.name}")
    return results


def batch_load_from_folder(folder_path: str) -> list[dict]:
    """
    Load all CSVs and JSONs from a folder.

    Args:
        folder_path: Path to folder.

    Returns:
        Combined list of raw medicine dicts.
    """
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    all_records = []

    for csv_file in folder.glob("*.csv"):
        try:
            records = load_csv(str(csv_file))
            all_records.extend(records)
        except Exception as e:
            print(f"[SKIP] {csv_file.name} — {e}")

    for json_file in folder.glob("*.json"):
        try:
            records = load_json(str(json_file))
            all_records.extend(records)
        except Exception as e:
            print(f"[SKIP] {json_file.name} — {e}")

    print(f"[INFO] Total records loaded from folder: {len(all_records)}")
    return all_records


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys, pprint
    if len(sys.argv) < 2:
        print("Usage: python csv_json_parser.py <path_to_csv_or_json>")
        sys.exit(1)

    fp = sys.argv[1]
    records = load_csv(fp) if fp.endswith(".csv") else load_json(fp)

    print(f"\nSample record:")
    pprint.pprint(records[0] if records else "No records")
    print(f"\nActive ingredients in record 0: {records[0]['active_ingredients']}")
    print(f"Total records: {len(records)}")