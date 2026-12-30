"""Read individual SMILES and draw their molecular structures."""

from html import escape
import re

from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdMolDescriptors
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


def structure_svg(molecule: Chem.Mol, width: int = 480, height: int = 136) -> str:
    """Draw a 2D structure, including specified stereochemistry."""
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    options = drawer.drawOptions()
    options.padding = 0.08
    options.fixedBondLength = 30
    options.clearBackground = False
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, molecule)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()
