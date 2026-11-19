"""Find Materials Project entries by formula and download their structures."""

import argparse
from mp_api.client import MPRester
import os

from ..queryStructure import queryStructure as qS
mpAPI = os.environ["MP_API_KEY"]


class queryPerovskite_Formula(qS):
    def __init__(self, FORMULA=None, QUERY_DIRS="QUERY",
                 QUERIED=None, BATCH_QUERY=9999):
        """
        Query and structurally verify candidate perovskite structures from Materials Project.

        Candidates are first identified based on formula_anonymous keyword and various others
        """
        
        self.formula = FORMULA 
        self.queried = set(QUERIED or [])

        super().__init__(
            QUERY_DIRS=QUERY_DIRS,
            BATCH_QUERY=BATCH_QUERY,
            log_name="queryFormula.log",
        )
        

    def obtain_ID(self):
        """
        Query candidate perovskite MPIDs manually based on the formula_anonymous
        from previous run (robocryst Query) or initialized in class

        Returns
        -------
        list(str)
            Union of MPIDs
        """
        self._log(f"Starting formula keyword search for formula: {self.formula}")

        with MPRester(mpAPI) as mpr:
            formula_docs = mpr.materials.summary.search(
                formula  = list(self.formula),
                energy_above_hull = (0,0.4),
                fields = ["material_id"],
                chunk_size = 1000, #set to 1000 for prod, 1 for test
                num_chunks = None, #set to None for prod, 1 for test

            )

            candidate_mpids = {d.material_id.string for d in formula_docs} - self.queried
        
        self._log(f"Formula search returned {len(candidate_mpids)} candidate MPIDs")
 
        self._log(f"Total {len(candidate_mpids)} candidate MPIDs successfully obtained")
        return list(candidate_mpids)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Search Materials Project structures by chemical formula."
    )
    parser.add_argument(
        "--formula", action="append", required=True,
        help="Formula to search (repeat the option for multiple formulas)."
    )
    parser.add_argument(
        "query_directory", nargs="?", default="QUERY",
        help="Directory for query input, CIF files, JSON, and logs."
    )
    args = parser.parse_args(argv)

    query = queryPerovskite_Formula(
        FORMULA=args.formula,
        QUERY_DIRS=args.query_directory,
    )
    ids = query.obtain_ID()
    if not ids:
        raise ValueError("query() called with an empty list of material IDs. Nothing to query.")
    query.query_ID(ids)


if __name__ == "__main__":
    main()
