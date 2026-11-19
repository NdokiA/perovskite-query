"""Find perovskite candidates with Robocrystallographer and download them."""

import argparse
from tqdm import tqdm
from mp_api.client import MPRester
import os

from ..queryStructure import queryStructure as qS
mpAPI = os.environ["MP_API_KEY"]

FIELDS  = [
    # Identifiers
    "material_id", "formula_pretty", "formula_anonymous",
    "chemsys", "nelements", "elements",
    "deprecated", "theoretical",
    # Structural
    "symmetry",
    "composition",
    "nsites",
    "structure",
    # Stability
    "formation_energy_per_atom",
    "energy_above_hull",
    "is_stable",
    # Electronic
    "band_gap", "is_gap_direct", "is_metal",
    "cbm", "vbm", "efermi",
    # Oxidation states
    "possible_species",
    "composition_reduced"
]

class queryPerovskite_Robocryst(qS):
    def __init__(self, QUERY_DIRS="QUERY", fields=FIELDS, BATCH_QUERY=9999):
        """
        Query and structurally verify candidate perovskite structures from Materials Project.
        Candidates are identified via a robocrystallographer keyword search (see `obtain_ID`)

        Parameters
        ----------
        fields : list(str), optional
            Fields of the projected output for MP queries on each structure, default is FIELDS.
        QUERY_DIRS : str, optional
            Directory for all query outputs. CIF files, JSON, and logs are
            written to conventional locations beneath it.
        """

        super().__init__(
            QUERY_DIRS=QUERY_DIRS,
            fields=fields,
            BATCH_QUERY=BATCH_QUERY,
            log_name="queryRobo.log",
        )
        self.robo_path = self.query_dir / "ROBOQUERY.json"

    def obtain_info(self):
        """
        Query candidate perovskite entries from Materials Project Robocrystallographer.
    
        Returns
        -------
        list[dict]
            List of Robocrystallographer documents containing all returned fields
            except ``fields_not_requested``.
        """
    
        self._log("Starting robocrys keyword search for 'perovskite'")
    
        with MPRester(mpAPI) as mpr:
            robocrys_docs = list(
                mpr.materials.robocrys.search(
                    keywords=["perovskite", "corner-sharing octahedra", "ABX3 framework", "BO6 octahedra"],
                    chunk_size=1000,   # 1000 for production
                    num_chunks=None,    # None for production
                )
            )
        
        self._log(f"Robocrys search returned {len(robocrys_docs)} candidate documents")
        self._log(f"Total {len(robocrys_docs)} candidate documents successfully obtained")

        self._timed("Processing queried structures", self.processing_info, robocrys_docs)
    
        return robocrys_docs

    def obtain_ID(self, robocrys_docs):
        IDs = {d.material_id.string for d in robocrys_docs}
        return list(IDs)

    def processing_info(self, docs):
        for doc in tqdm(
            docs,
            desc="Processing Robocrys documents",
            unit="doc"
        ):
            data = {
                k: v
                for k, v in doc.model_dump().items()
                if k not in {"fields_not_requested", "last_updated"}
            }
    
            # Convert MPID object to string for filename/JSON
            data["material_id"] = doc.material_id.string
    
            self.save_json(data, self.robo_path)

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Search Robocrystallographer for perovskite candidates."
    )
    parser.add_argument(
        "query_directory", nargs="?", default="QUERY",
        help="Directory for query input, CIF files, JSON, and logs."
    )
    args = parser.parse_args(argv)

    query = queryPerovskite_Robocryst(QUERY_DIRS=args.query_directory)
    documents = query.obtain_info()
    ids = query.obtain_ID(documents)
    if ids:
        query.query_ID(ids)


if __name__ == "__main__":
    main()
    
