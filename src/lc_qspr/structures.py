"""Read individual SMILES and draw their molecular structures."""

from html import escape
import re

from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdFMCS, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D


def molecule_from_smiles(smiles: str) -> Chem.Mol:
    """Read a complete SMILES string for a molecule with defined elements."""
    if not smiles.strip():
        raise ValueError("Enter a SMILES string or draw a molecule.")
    parameters = Chem.SmilesParserParams()
    parameters.parseName = False
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles.strip(), parameters)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError("Could not read this SMILES. Check ring numbers, brackets, bond orders and atom valences.")
    if any(atom.GetAtomicNum() == 0 for atom in molecule.GetAtoms()):
        raise ValueError("Replace each wildcard or attachment point with a chemical element.")
    if any(
        group.GetGroupType() != Chem.StereoGroupType.STEREO_ABSOLUTE
        for group in molecule.GetStereoGroups()
    ):
        raise ValueError(
            "Enhanced stereochemistry groups (AND/OR mixtures) are not supported. "
            "Use explicit tetrahedral (@/@@) stereocentres instead."
        )
    return molecule


def carbon_and_nitrogen_count(molecule: Chem.Mol) -> int:
    """Count carbon and nitrogen atoms for checking the training-size domain."""
    return sum(1 for atom in molecule.GetAtoms() if atom.GetAtomicNum() in (6, 7))


def differs_only_in_stereochemistry(first: Chem.Mol, second: Chem.Mol) -> bool:
    """Return True when two molecules differ only in assigned stereochemistry."""
    first_iso = Chem.MolToSmiles(first, isomericSmiles=True)
    second_iso = Chem.MolToSmiles(second, isomericSmiles=True)
    if first_iso == second_iso:
        return False
    return Chem.MolToSmiles(first, isomericSmiles=False) == Chem.MolToSmiles(
        second, isomericSmiles=False
    )


def molecule_summary(molecule: Chem.Mol) -> dict[str, object]:
    """Return compact formula, mass, topology and stereocentre counts for a molecule."""
    formula = rdMolDescriptors.CalcMolFormula(molecule)
    formula_html = re.sub(r"(?<=[A-Za-z\)])(\d+)", r"<sub>\1</sub>", escape(formula))
    return {
        "smiles": Chem.MolToSmiles(molecule),
        "formula": formula,
        "formula_html": formula_html,
        "molecular_weight": float(Descriptors.MolWt(molecule)),
        "heavy_atoms": int(molecule.GetNumHeavyAtoms()),
        "rings": int(rdMolDescriptors.CalcNumRings(molecule)),
        "carbon_and_nitrogen": carbon_and_nitrogen_count(molecule),
        "chiral_centres": int(len(Chem.FindMolChiralCenters(molecule, includeUnassigned=False))),
    }


def changed_substructure(
    molecule: Chem.Mol, reference: Chem.Mol
) -> tuple[list[int], list[int]]:
    """Return atom and bond indices in ``molecule`` that differ from ``reference``."""
    if Chem.MolToSmiles(molecule) == Chem.MolToSmiles(reference):
        return [], []
    min_atoms = min(reference.GetNumAtoms(), molecule.GetNumAtoms())
    if min_atoms < 4:
        return [], []
    mcs = rdFMCS.FindMCS(
        [reference, molecule],
        completeRingsOnly=True,
        ringMatchesRingOnly=True,
        timeout=1,
    )
    if (
        mcs.canceled
        or mcs.numAtoms < max(4, int(0.45 * min_atoms))
        or mcs.numAtoms >= molecule.GetNumAtoms()
    ):
        return [], []
    query = Chem.MolFromSmarts(mcs.smartsString)
    if query is None:
        return [], []
    match = molecule.GetSubstructMatch(query)
    if not match:
        return [], []
    matched = set(match)
    highlight_atoms = [
        index for index in range(molecule.GetNumAtoms()) if index not in matched
    ]
    highlight_bonds = [
        bond.GetIdx()
        for bond in molecule.GetBonds()
        if bond.GetBeginAtomIdx() not in matched or bond.GetEndAtomIdx() not in matched
    ]
    return highlight_atoms, highlight_bonds


def structure_svg(
    molecule: Chem.Mol,
    width: int = 480,
    height: int = 136,
    *,
    reference: Chem.Mol | None = None,
    highlight_atoms: list[int] | None = None,
    highlight_bonds: list[int] | None = None,
) -> str:
    """Draw a 2D structure, optionally highlighting differences from ``reference``."""
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    options = drawer.drawOptions()
    options.padding = 0.08
    options.fixedBondLength = 30
    options.clearBackground = False
    if highlight_atoms is not None or highlight_bonds is not None:
        hl_atoms = list(highlight_atoms or ())
        hl_bonds = list(highlight_bonds or ())
    elif reference is not None:
        hl_atoms, hl_bonds = changed_substructure(molecule, reference)
    else:
        hl_atoms, hl_bonds = [], []
    if hl_atoms or hl_bonds:
        colour = (0.78, 0.92, 0.88)
        rdMolDraw2D.PrepareAndDrawMolecule(
            drawer,
            molecule,
            highlightAtoms=hl_atoms,
            highlightBonds=hl_bonds,
            highlightAtomColors={index: colour for index in hl_atoms},
            highlightBondColors={index: colour for index in hl_bonds},
            highlightAtomRadii={index: 0.36 for index in hl_atoms},
        )
        drawer.FinishDrawing()
        return drawer.GetDrawingText()
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, molecule)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()
