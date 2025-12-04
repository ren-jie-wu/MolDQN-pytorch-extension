"""Tools for manipulating graphs and converting from atom and pair features."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import sys
import os
import csv

import numpy as np
import torch.nn as nn

from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem import RDConfig
from rdkit.Chem import QED

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer


def get_fingerprint(smiles, fingerprint_length, fingerprint_radius):
    """
    Gets Morgan Fingerprint of a specific SMILES string.

    Args:
      smiles: String. The SMILES string of the molecule.
      fingerprint_length: int. The length of the fingerprint.
      fingerprint_radius: int. The radius of the fingerprint.

    Returns:
      np.array. shape = (fingerprint_length,). The Morgan fingerprint.
    """
    if smiles is None:
        return np.zeros((fingerprint_length,))
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return np.zeros((fingerprint_length,))
    fingerprint = AllChem.GetMorganFingerprintAsBitVect(
        molecule, fingerprint_radius, fingerprint_length
    )
    arr = np.zeros((1,))
    # ConvertToNumpyArray takes ~ 0.19 ms, while
    # np.asarray takes ~ 4.69 ms
    DataStructs.ConvertToNumpyArray(fingerprint, arr)
    return arr


def atom_valences(atom_types):
    """
    Creates a list of valences corresponding to atom_types.

    Note that this is not a count of valence electrons, but a count of the
    maximum number of bonds each element will make. For example, passing
    atom_types ['C', 'H', 'O'] will return [4, 1, 2].

    Args:
      atom_types: List of string atom types, e.g. ['C', 'H', 'O'].

    Returns:
      List of integer atom valences.
    """
    periodic_table = Chem.GetPeriodicTable()
    return [
        max(list(periodic_table.GetValenceList(atom_type))) for atom_type in atom_types
    ]


def get_scaffold(mol):
    """
    Computes the Bemis-Murcko scaffold for a molecule.

    Args:
      mol: RDKit Mol.

    Returns:
      String scaffold SMILES.

    Example:
      >>> mol = Chem.MolFromSmiles('Cc1ccccc1')
      >>> get_scaffold(mol)
      'c1ccccc1'
    """
    return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol), isomericSmiles=True)


def contains_scaffold(mol, scaffold):
    """
    Checks if a molecule contains a given scaffold.

    Args:
      mol: RDKit Mol.
      scaffold: String scaffold SMILES.

    Returns:
      Boolean whether scaffold is found in mol.

    Notes:
      This is more advanced than simply computing scaffold equality (i.e.
      scaffold(mol_a) == scaffold(mol_b)). This method allows the target scaffold to
      be a subset of the (possibly larger) scaffold in mol.
    """
    pattern = Chem.MolFromSmiles(scaffold)
    matches = mol.GetSubstructMatches(pattern)
    return bool(matches)


def get_largest_ring_size(molecule):
    """
    Calculates the largest ring size in the molecule.

    Refactored from
    https://github.com/wengong-jin/icml18-jtnn/blob/master/bo/run_bo.py

    Args:
      molecule: Chem.Mol. A molecule.

    Returns:
      Integer. The largest ring size.
    """
    cycle_list = molecule.GetRingInfo().AtomRings()
    if cycle_list:
        cycle_length = max([len(j) for j in cycle_list])
    else:
        cycle_length = 0
    return cycle_length


def penalized_logp(molecule):
    """
    Calculates the penalized logP of a molecule.

    Refactored from
    https://github.com/wengong-jin/icml18-jtnn/blob/master/bo/run_bo.py
    See Junction Tree Variational Autoencoder for Molecular Graph Generation
    https://arxiv.org/pdf/1802.04364.pdf
    Section 3.2
    Penalized logP is defined as:
    y(m) = logP(m) - SA(m) - cycle(m)
    y(m) is the penalized logP,
    logP(m) is the logP of a molecule (defined as the partition coefficient of 
    a molecule between aqueous and lipophilic phases),
    SA(m) is the synthetic accessibility score,
    cycle(m) is the largest ring size minus by six in the molecule.

    Args:
      molecule: Chem.Mol. A molecule.

    Returns:
      Float. The penalized logP value.

    """
    log_p = Descriptors.MolLogP(molecule)
    sas_score = sascorer.calculateScore(molecule)
    largest_ring_size = get_largest_ring_size(molecule)
    cycle_score = max(largest_ring_size - 6, 0)
    return log_p - sas_score - cycle_score


def normalized_sa_score(molecule):
    """
    Normalizes the SA score to be between 0 and 1, and flips it to make it as a reward.
    Args:
      molecule: Chem.Mol. A molecule.

    Returns:
      Float. The normalized SA score.
    """
    sa = sascorer.calculateScore(molecule)
    sa = 1 - (sa - 1) / 9 # normalize to 0-1 and flip
    return sa


def qed_sa_reward(molecule, alpha=0.6):
    qed = QED.qed(molecule)
    sa = normalized_sa_score(molecule)
    r = qed * alpha + sa * (1-alpha)
    return r


class CSVWriter:
    """
    Writes data to a CSV file.
    `log_dir` is the directory to save the CSV files.
    """
    def __init__(self, log_dir):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.fs = {}
        self.writers = {}

    def add_row(self, tag, value, global_step):
        """
        Adds a row to the CSV file.
        `tag` is the tag of the data and will be used as the filename of the CSV file.
        `global_step` and `value` are the two columns of the CSV file to be written.
        """
        if tag not in self.fs:
            self.fs[tag] = open(os.path.join(self.log_dir, tag + ".csv"), "w", newline="")
            self.writers[tag] = csv.writer(self.fs[tag])
            self.writers[tag].writerow(["step", "value"])
        self.writers[tag].writerow([global_step, value])
        self.fs[tag].flush()

    def close(self):
        """
        Closes all the CSV files.
        """
        for tag in self.fs:
            self.fs[tag].close()