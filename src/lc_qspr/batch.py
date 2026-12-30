"""Read SMILES lists and align batch predictions with the original rows."""

from __future__ import annotations

from collections.abc import Callable
from io import StringIO
from pathlib import Path

import pandas as pd
from rdkit import Chem

from .structures import molecule_from_smiles


SUMMARY_COLUMNS = ["predicted_phase_sequence", "pred_Melting", "pred_Clearing"]


def read_smiles_list(filename: str, contents: bytes) -> pd.DataFrame:
    """Read a UTF-8 CSV or a plain-text list without coercing identifiers to numbers."""
    text = contents.decode("utf-8-sig")
    suffix = Path(filename).suffix.lower()
    if not text.strip():
        raise ValueError("The file is empty.")

    if suffix == ".csv":
        table = pd.read_csv(StringIO(text), header=None, dtype=str, keep_default_na=False)
        headers = table.iloc[0].str.strip().str.casefold().tolist()
        if headers.count("smiles") > 1:
            raise ValueError("A CSV needs exactly one column named SMILES.")
        if headers.count("smiles") == 1:
            if headers.count("id") > 1:
                raise ValueError("A CSV needs at most one column named ID.")
            result = pd.DataFrame({"SMILES": table.iloc[1:, headers.index("smiles")]})
            if "id" in headers:
                result.insert(0, "ID", table.iloc[1:, headers.index("id")])
        elif table.shape[1] == 1:
            first_cell = headers[0]
            if (";" in first_cell or "\t" in first_cell) and "smiles" in first_cell:
                raise ValueError(
                    "This file is not comma-separated. Save it as a comma-separated CSV."
                )
            result = table.set_axis(["SMILES"], axis="columns")
        else:
            raise ValueError("A CSV with multiple columns needs one column named SMILES.")
    elif suffix in {".smi", ".txt"}:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        result = pd.DataFrame({"SMILES": lines})
        if suffix == ".smi":
            # In named SMILES files, preserve complete CXSMILES blocks (`|...|`).
            # If a field starts with `|` without a valid closing delimiter and boundary,
            # retain it in SMILES so validation flags the malformed line explicitly.
            parsed_smiles: list[str] = []
            parsed_ids: list[str] = []
            has_any_id = False
            for line in lines:
                parts = line.split(None, 1)
                if len(parts) == 1:
                    parsed_smiles.append(parts[0])
                    parsed_ids.append("")
                    continue
                base, rest = parts
                if rest.startswith("|"):
                    closing = rest.find("|", 1)
                    if closing == -1 or (
                        closing + 1 < len(rest) and not rest[closing + 1].isspace()
                    ):
                        parsed_smiles.append(line)
                        parsed_ids.append("")
                        continue
                    cx_block = rest[: closing + 1]
                    remainder = rest[closing + 1 :].strip()
                    parsed_smiles.append(f"{base} {cx_block}")
                    parsed_ids.append(remainder)
                    if remainder:
                        has_any_id = True
                else:
                    parsed_smiles.append(base)
                    parsed_ids.append(rest)
                    has_any_id = True
            result = pd.DataFrame({"SMILES": parsed_smiles})
            if has_any_id:
                result.insert(0, "ID", parsed_ids)
    else:
        raise ValueError("Choose a CSV, SMI or TXT file.")

    if result.empty:
        raise ValueError("The file contains no molecules.")
    return result.reset_index(drop=True)


def predict_smiles_list(
    inputs: pd.DataFrame, predict: Callable[[list[str]], pd.DataFrame], model: str
) -> pd.DataFrame:
    """Predict unique molecules in batches and retain duplicates and invalid input rows."""
    canonical = []
    errors = []
    for smiles in inputs["SMILES"]:
        try:
            canonical.append(Chem.MolToSmiles(molecule_from_smiles(smiles)))
            errors.append("")
        except ValueError as error:
            canonical.append(None)
            errors.append(str(error))

    unique = list(dict.fromkeys(value for value in canonical if value is not None))
    # Mordred constructs a wide descriptor table. Bound its peak size on the shared CPU.
    batch_size = 64
    summaries = [
        predict(unique[start:start + batch_size]).set_index("SMILES")[SUMMARY_COLUMNS]
        for start in range(0, len(unique), batch_size)
    ]
    lookup = pd.concat(summaries) if summaries else pd.DataFrame(columns=SUMMARY_COLUMNS)
    aligned = lookup.reindex(canonical).reset_index(drop=True)
    result = pd.concat([inputs.reset_index(drop=True), aligned], axis="columns")
    result["model"] = model
    result["error"] = errors
    return result
