import pandas as pd 
import numpy as np
import json, os 
from pymatgen.core import Structure, Element
from pymatgen.io.cif import CifWriter
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from collections import Counter 
import matplotlib.pyplot as plt
from pathlib import Path 
from utils import *

from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

SYMMETRY_FIELDS = (
    "crystal_system",
    "symbol",
    "hall",
    "number",
    "point_group",
    "symprec",
    "angle_tolerance",
)

        
class exploratoryPerovskite:
    def __init__(self, paths, Ehull_lim = 0.15, numAtom_lim  = 20, save_path = None, 
                 symprec = 0.1, angle_tolerance=5.0):
        self.paths = [paths] if isinstance(paths, str) else list(paths)
        self.Ehull_lim = Ehull_lim 
        self.numAtom_lim = numAtom_lim
        self.save_path = save_path

        self.symprec = symprec
        self.angle_tolerance = angle_tolerance

    def load_dataset(self):
        allQuery = []
        for path in self.paths:
            cif_dir = Path(path)
            mainQuery = pd.DataFrame(load_json(cif_dir / "QUERY.json"))
            tolQuery = pd.DataFrame(load_json(cif_dir / "TOLERANCE_QUERY.json"))
            oxiQuery = pd.DataFrame(load_json(cif_dir / "OXIDATION_QUERY.json"))

            combinedQuery = (
                mainQuery
                .merge(tolQuery, how="inner", on="material_id")
                .merge(oxiQuery[["material_id", "state_tier"]], how="left", on="material_id")
            )

            combinedQuery["structure"] = combinedQuery["material_id"].map(
                lambda mpid: self.obtain_cif(cif_dir, mpid)
            )
            combinedQuery["count_atom"] = combinedQuery["structure"].map(len)

            if "symmetry" not in combinedQuery.columns:
                combinedQuery["symmetry"] = None

            combinedQuery["symmetry"] = [
                self.obtain_symmetry(
                    structure,
                    existing,
                    symprec=self.symprec,
                    angle_tolerance=self.angle_tolerance,
                )
                for structure, existing in zip(
                    combinedQuery["structure"], combinedQuery["symmetry"]
                )
            ]

            allQuery.append(combinedQuery)
        return pd.concat(allQuery, ignore_index=True)

    @staticmethod
    def obtain_cif(cif_dir, mpid):
        return Structure.from_file(cif_dir / "CIF" / f"{mpid}.cif")

    @staticmethod
    def obtain_symmetry(structure, existing=None, symprec=0.1, angle_tolerance=5.0):
        if isinstance(existing, dict) and existing.get("number") is not None:
            return {key: existing.get(key) for key in SYMMETRY_FIELDS}

        try:
            sga = SpacegroupAnalyzer(
                structure, symprec=symprec, angle_tolerance=angle_tolerance
            )
            return {
                "crystal_system": sga.get_crystal_system().capitalize(),
                "symbol": sga.get_space_group_symbol(),
                "hall": sga.get_hall(),
                "number": sga.get_space_group_number(),
                "point_group": sga.get_point_group_symbol(),
                "symprec": symprec,
                "angle_tolerance": angle_tolerance,
            }
        except Exception:
            return {key: None for key in SYMMETRY_FIELDS}
        
    def obtain_heavy_element(self, combinedQuery, which_sites):
        unique_element = {
            element
            for site in which_sites
            for elements in combinedQuery[site]
            for element in elements
        }
        return {e for e in unique_element if Element(e).Z > 84}

    def filter_x_element(self, combinedQuery):
        allowed_x = {"S", "N", "O", "F", "Cl", "Br", "I"}
    
        condition = combinedQuery["x_elements"].map(
            lambda elements: all(e in allowed_x for e in elements)
        )
    
        return combinedQuery.loc[condition].copy()
    
    def filter_heavy_element(self, combinedQuery):
        sites = ["a_elements", "b_elements", "x_elements"]
        heavy = self.obtain_heavy_element(combinedQuery, sites)
        condition = np.logical_and.reduce([
            combinedQuery[site].map(heavy.isdisjoint)
            for site in sites
        ])
        return combinedQuery.loc[condition].copy()

    def filter_Ehull(self, combinedQuery):
        condition_Ehull = (combinedQuery["energy_above_hull"] < self.Ehull_lim)
        return combinedQuery.loc[condition_Ehull]

    def filter_numAtoms(self, combinedQuery):
        condition_numAtom = (combinedQuery["count_atom"] <= self.numAtom_lim)
        return combinedQuery.loc[condition_numAtom]

    def save_file(self, combinedQueryFiltered):
        save_path = Path(self.save_path)
        figure_path = save_path / "Figures"
        cif_path = save_path / "Structures" 

        figure_path.mkdir(parents=True, exist_ok=True)
        cif_path.mkdir(parents=True, exist_ok=True)

        try:
            # energy_above_hull
            plot_histogram(
                combinedQueryFiltered["energy_above_hull"],
                bins=50,
                xlabel=r"Energy Above Hull $\Delta E_{hull}$ (eV/atom)",
                title="Energy Above Hull Distribution",
                path=figure_path / "eHull.png"
            )
        except KeyError:
            print("Key 'energy_above_hull' not available")
        
        try:
            # band_gap
            plot_histogram(
                combinedQueryFiltered["band_gap"],
                bins=50,
                xlabel=r"Band Gap $\Delta E_g$ (eV)",
                title="Band Gap Distribution",
                path=figure_path / "bandGap.png",
            )
        except KeyError:
            print("Key 'band_gap' not available")

        #octahedral factor 
        plot_histogram(combinedQueryFiltered["octahedral_factor"],
                       bins = 50,
                       xlabel = r"Octahedral Factor",
                       title = "Octahedral Factor Distribution",
                       path = figure_path / "octahedralFactor.png",
                       highlight_range = (0.414, 0.732)
                      )

        #goldschmidt
        plot_histogram(combinedQueryFiltered["goldschmidt_t"],
                       bins = 50,
                       xlabel = r"Goldschmidt (t)",
                       title = "Goldschmidt Tolerance Distribution",
                       path = figure_path / "goldschmidt.png",
                       highlight_range = (0.71, 1.1)
                      )

        #bartel_tau
        bartel_tau = combinedQueryFiltered["bartel_tau"].dropna()
        bartel_tau = bartel_tau[(bartel_tau >= 0) & (bartel_tau <= 6)]
        plot_histogram(bartel_tau,
                       bins = 50,
                       xlabel = r"Bartel ($\tau$)",
                       title = "Bartel Tolerance Distribution",
                       path = figure_path / "bartel.png",
                       highlight_range = (0, 4.18)
                      )

        #count atom
        plot_histogram(combinedQueryFiltered["count_atom"],
                       bins = 10,
                       xlabel = r"Atom Count",
                       title = "Atom Count Distribution",
                       path = figure_path / "countAtom.png"
                      )

        for _, row in combinedQueryFiltered.iterrows():
            material_id = row["material_id"]
            structure = row["structure"]
    
            cif_file = cif_path / f"{material_id}.cif"
    
            CifWriter(structure).write_file(cif_file)
        
        combinedQueryFiltered = combinedQueryFiltered.drop(columns=["structure"]) 
        combinedQueryFiltered.to_csv(save_path / "dataset.csv", index=False)


    def run(self):
        combinedQuery = self.load_dataset()
        combinedQuery = self.filter_heavy_element(combinedQuery)
        combinedQuery = self.filter_x_element(combinedQuery)
        try:
            combinedQuery = self.filter_Ehull(combinedQuery)
        except KeyError:
            print("Key 'energy_above_hull' not available")
        combinedQueryFiltered = self.filter_numAtoms(combinedQuery)
        self.save_file(combinedQueryFiltered)
        return combinedQueryFiltered

if __name__ == "__main__":
    exploreMP = exploratoryPerovskite(paths = ["database/datasetRaw/Robocryst", "database/datasetRaw/Formula"],
              save_path = "database/dataset/MatProject")
    exploreMP.run()

    exploreMP = exploratoryPerovskite(paths = ["database/datasetRaw/Perov5"],
              save_path = "database/dataset/Perov5")
    exploreMP.run()

    exploreMP = exploratoryPerovskite(paths = ["database/datasetRaw/Contribs"],
              save_path = "database/datasetRaw/Contribs")
    exploreMP.run()
    
    
        
        

    
            