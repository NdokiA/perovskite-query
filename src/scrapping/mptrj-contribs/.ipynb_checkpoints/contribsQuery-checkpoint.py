"""Download perovskite contributions from MPContribs."""

import argparse
import time
import os

from tqdm.auto import tqdm
from ..queryStructure import queryStructure as qS
mpAPI = os.environ["MP_API_KEY"]

class queryPerovskite_Contribs(qS):
    def __init__(self, QUERY_DIRS="CQUERY"):
        super().__init__(
            QUERY_DIRS=QUERY_DIRS,
            log_name="queryContrib.log",
        )
        from mpcontribs.client import Client

        self.client = Client(apikey=mpAPI, project="Multinary_Oxides")

    def query_data(self):
        query = self.client.download_contributions(
            query = {"data__perovskite__exact": "Yes"},
            include=["structures"]
        )
        return query

    def obtain_json(self, query):

        query_dict = {
            "material_id": query["id"],
            "formula_pretty": query["formula"],
            "tolerance_t": query["data"]["tolerance"]["t"]["value"],
            "tolerance_tau": query["data"]["tolerance"]["tau"]["value"],
            "formation_energy": query["data"]["dH"]["formation"]["value"],
            "decomposition_energy": query["data"]["dH"]["decomposition"]["value"],
            "is_perovskite":  query["data"]["perovskite"] == "Yes",
            "structure": query["structures"][0]
            }

        return query_dict

    def query_ID(self):
        start = time.perf_counter()
        self._log(f"Querying Contrib MP Perovskite")

        query = self._timed("Querying MP-Contribs Data", self.query_data)
        self._log("Saving Data...")
        if query is None:
            raise RuntimeError("MPContribs query failed; see the log for details")
        for doc in tqdm(query, desc = "Processing query results", unit = "material"):
            doc_dict = self.obtain_json(doc)
            self.save_cif(doc_dict)
            self.save_json(doc_dict)

        elapsed = time.perf_counter() - start
        self._log(f"Query completed in {elapsed:.3f} s")

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Download perovskite contributions from MPContribs."
    )
    parser.add_argument(
        "query_directory", nargs="?", default="CQUERY",
        help="Directory for CIF files, JSON, and logs."
    )
    args = parser.parse_args(argv)

    query = queryPerovskite_Contribs(QUERY_DIRS=args.query_directory)
    query.query_ID()


if __name__ == "__main__":
    main()