# Earthquake Risk and the Geography of Urban Regeneration Designations in Istanbul

Supplemental material for the manuscript of the same title (Bozdağ, Eren and Karkınlı).

supplemental_material.pdf
- Sections S1-S5: compilation of decisions and boundary reconstruction, covered stock and additional analyses,
  rail networks by period, all decisions, alternative specifications
- Tables S1-S4 and Figs. S1-S4 cited in the manuscript

data/
- istanbul_decisions_raw.csv: Official Gazette items for Istanbul (date, decision number, act, district, neighbourhoods, title, URL)
- legal_basis.csv: provision of Law 6306 cited by each decision
- riskli_alan_final.gpkg: reconstructed designation polygons (EPSG:5254) with quality flags
- polygon_final_quality.csv: polygon area, stated area, chosen reading and quality class per decision
- supplement_decisions.csv: Table S3 of the supplementary material
- targeting_by_set.csv, robustness.csv, selection_model.csv, decision_risk_percentiles.csv, covered_stock_profile.csv,
  concentration_curve.csv, polygon_location_check.csv, rail_stations_by_period.csv, morphology_within.csv, summary.json,
  additional_checks.json, RESULTS_DIGEST.md: results
- table_breaks.csv: coordinate pages separated by a sketch map, where a new ring starts

code/ (Python 3.14; exact package versions in code/requirements.txt)
- rg_crawl.py: Official Gazette index scan; parse_ist.py, match_ist.py: Istanbul decisions and neighbourhood matching
- d05_annex_ocr.py, d06_polygons.py, d07_hull_polygons.py, d08_select_polygons.py: boundary reconstruction and checks
  (d06 is run eight times: "" and "_300" readings, each with and without the arguments "seq" and "nosplit")
- d09_mahalle_polygons.py: neighbourhood boundaries; d10_legal_basis.py: provision cited
- d11_analysis.py: coverage, benchmarks, district bootstrap with percentile and BCa intervals, sensitivity analyses,
  logistic regression (numpy default_rng, seed 20261109; the leave-out checks for decision 2012/4099 use seed 20261110)
- d12_figures.py, d13_tables.py, d16_supplement.py: figures and tables; d19_rail_periods.py: stations by period
- d21_morphology.py: building form inside and outside designated areas; d14_bib.py: reference metadata from DOIs
- d00_buildings_download.sh: Overture building tiles; targeting.py: helper functions
Input data (municipal open data, Overture Maps release 2026-10-21.0, Official Gazette) are downloaded from the sources
cited in the paper.

Run order: rg_crawl.py, parse_ist.py, match_ist.py, d05-d10, d11_analysis.py, d12_figures.py, d13_tables.py,
d16_supplement.py, d19_rail_periods.py, d21_morphology.py. Paths are relative to the project root (parent of code/).
