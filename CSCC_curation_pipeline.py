from rdkit.Chem import MolFromSmiles, MolToSmiles, RemoveHs, AssignStereochemistry, GetMolFrags
from molvs.charge import Reionizer, Uncharger
from molvs.fragment import LargestFragmentChooser
from molvs.metal import MetalDisconnector
from molvs.normalize import Normalizer
from molvs.tautomer import TautomerCanonicalizer

disconnector = MetalDisconnector()
chooser = LargestFragmentChooser()
normalizer = Normalizer()
tautomer_canonicalizer = TautomerCanonicalizer()
reionizer = Reionizer()
uncharger = Uncharger()

# H, B, C, N, O, F, Si, P, S, Cl, Se, Br, I
ALLOWED_Z = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}


def is_mixture(mol):
    organic = {
        MolToSmiles(f)
        for f in GetMolFrags(mol, asMols=True)
        if any(a.GetAtomicNum() == 6 for a in f.GetAtoms())
    }
    return len(organic) > 1


def is_valid_parent(mol):
    atoms = list(mol.GetAtoms())
    if not atoms:
        return False
    has_carbon = any(a.GetAtomicNum() == 6 for a in atoms)
    only_allowed = all(a.GetAtomicNum() in ALLOWED_Z for a in atoms)
    return has_carbon and only_allowed


def ejecutar_curado(df, nombre_columna):
    print(f'Iniciando curado en la columna: {nombre_columna}')

    def curation(smiles):
        if not isinstance(smiles, str) or not smiles.strip():
            return None, 'rejected: empty input'
        try:
            mol = MolFromSmiles(smiles, sanitize=True)
            if mol is None:
                return None, 'rejected: invalid SMILES'

            mol = RemoveHs(mol)
            mol = disconnector.disconnect(mol)

            status = 'ok'
            if is_mixture(mol):          # antes del chooser
                status = 'ok: multi-component, largest fragment kept'

            mol = chooser.choose(mol)
            if not is_valid_parent(mol):
                return None, 'rejected: disallowed elements or no carbon'

            mol = normalizer.normalize(mol)
            mol = tautomer_canonicalizer.canonicalize(mol)
            mol = reionizer.reionize(mol)
            mol = uncharger.uncharge(mol)

            AssignStereochemistry(mol, force=True, cleanIt=True)
            return MolToSmiles(mol, isomericSmiles=True), status

        except Exception as e:
            return None, f'rejected: processing error ({e})'

    # --- Aplicación del proceso (4 espacios, fuera de curation) ---
    df_clean = df.copy()
    res = df_clean[nombre_columna].apply(curation)
    df_clean['Smiles_curated'] = [r[0] for r in res]
    df_clean['Curation_status'] = [r[1] for r in res]

    es_rechazado = df_clean['Smiles_curated'].isna()
    df_rejected = df_clean[es_rechazado].drop(columns=['Smiles_curated']).reset_index(drop=True)
    df_clean = df_clean[~es_rechazado]

    es_duplicado = df_clean.duplicated(subset=['Smiles_curated'], keep='first')
    df_duplicates = df_clean[es_duplicado].reset_index(drop=True)
    df_clean = df_clean[~es_duplicado].reset_index(drop=True)

    print(f'Curación terminada. {len(df_clean)} únicos, '
          f'{len(df_duplicates)} duplicados, {len(df_rejected)} rechazados.')
    return df_clean, df_duplicates, df_rejected