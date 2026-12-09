"""Cheminformatics example: SMILES -> RDKit descriptors + Tanimoto AdditiveKernel -> KDBoost.

Requires optional RDKit: ``pip install rdkit``.
"""

from __future__ import annotations

import numpy as np

from kdboost import AdditiveKernel, KDBoostRegressor, KernelComponent, TanimotoKernel


def featurize_smiles(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Extract physicochemical covariates (X) and binary fingerprints (S) from SMILES."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors, rdFingerprintGenerator

    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    rdk_gen = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=1024)

    cov_rows = []
    fp_rows = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smi!r}")
        cov_rows.append(
            [
                Descriptors.MolWt(mol),
                Descriptors.MolLogP(mol),
                Descriptors.TPSA(mol),
                Descriptors.NumHDonors(mol),
                Descriptors.NumHAcceptors(mol),
                Descriptors.NumRotatableBonds(mol),
            ]
        )
        m_arr = np.zeros((1024,), dtype=float)
        r_arr = np.zeros((1024,), dtype=float)
        DataStructs.ConvertToNumpyArray(morgan_gen.GetFingerprint(mol), m_arr)
        DataStructs.ConvertToNumpyArray(rdk_gen.GetFingerprint(mol), r_arr)
        fp_rows.append(np.concatenate([m_arr, r_arr]))

    return np.asarray(cov_rows, dtype=float), np.asarray(fp_rows, dtype=float)


def main() -> None:
    # Minimal illustrative dataset of small drug-like molecules
    base_smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "CC(=O)Nc1ccc(O)cc1",
        "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",
        "CCN(CC)CCOC(=O)c1ccc(N)cc1",
        "Cc1ccc(S(=O)(=O)N)cc1",
        "O=C(O)c1ccccc1O",
        "c1ccc2c(c1)ccc3ccccc32",
        "CC(C)NCC(O)COc1cccc2ccccc12",
    ]
    smiles = base_smiles * 4
    rng = np.random.default_rng(0)
    X, S = featurize_smiles(smiles)
    y = -0.01 * X[:, 2] + 0.4 * X[:, 1] + rng.normal(0.0, 0.25, size=len(smiles))

    # Standardize covariates using training fold only
    tr, te = np.arange(32), np.arange(32, len(smiles))
    mu_x, sd_x = X[tr].mean(axis=0), np.maximum(X[tr].std(axis=0), 1e-8)
    X_std = (X - mu_x) / sd_x

    # Combine ECFP4 and RDKit-path Tanimoto kernels in an additive GP component
    kernel = AdditiveKernel(
        [
            KernelComponent("ecfp4", TanimotoKernel(), slice(0, 1024)),
            KernelComponent("rdkit_path", TanimotoKernel(), slice(1024, 2048)),
        ]
    )

    model = KDBoostRegressor(
        kernel=kernel,
        n_estimators=20,
        max_depth=3,
        fit_kernel=True,
        warm_start_kernel=True,
        random_state=0,
    ).fit(X_std[tr], y[tr], structured=S[tr])

    mean, std = model.predict(X_std[te], structured=S[te], return_std=True)
    unc = model.predict_uncertainty(X_std[te], structured=S[te])
    contrib = model.reference_contributions(X_std[te], structured=S[te])

    print("Predicted mean:", np.round(mean[:4], 3))
    print("Total std:     ", np.round(std[:4], 3))
    print("Epistemic std: ", np.round(unc["epistemic_std"][:4], 3))
    print("Top reference molecule index for test 0:", int(np.argmax(np.abs(contrib[0]))))


if __name__ == "__main__":
    main()
