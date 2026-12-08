# Pabulib elections

Pabulib collects participatory budgeting elections. Each file records an election's budget, the proposed projects and their costs, and the votes cast. The platform treats projects as **unit-cost candidates** in a fixed-size approval committee. The published costs and budget remain available as metadata.

The ten Warsaw elections below are bundled in `dataset/pabulib/selected/` and can be loaded offline. To use other elections, download individual `.pb` files or the data archive from Pabulib and place the extracted files in `dataset/pabulib/raw/`. That directory is excluded from version control. See Faliszewski, Flis, Peters, Pierczynski, Skowron, Stolicki, Szufa and Talmon, *Participatory Budgeting: Data, Tools, and Analysis*, IJCAI 2023. The publisher provides the data and terms of use at [pabulib.org](https://pabulib.org/).

## Selected instances

The first five are the cases discussed by name in Boehmer, Glessen and Peters, *Justified Representation in Approval Voting: How Likely Is It?* The last five have 11 to 21 projects, allowing exact committee enumeration, and include both voter neighborhoods and project categories. Each key links to the original file as distributed. The two seat-count columns show the half-size convention and the number of projects officially selected.

| Selection key | Projects | Voters | Half-size seats | Officially selected | Distinct ballots | Known neighborhoods |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [wysokie_okecie_2017](pabulib/selected/Poland_Warszawa_2017_Wysokie_Okecie.pb) | 22 | 729 | 11 | 18 | 341 | 0 |
| [ursynow_wp_2018](pabulib/selected/Poland_Warszawa_2018_Ursynow_Wysoki_Poludniowy.pb) | 48 | 4,392 | 24 | 23 | 3,413 | 0 |
| [praga_polnoc_2017](pabulib/selected/Poland_Warszawa_2017_Praga-Polnoc.pb) | 33 | 1,978 | 16 | 17 | 1,462 | 2 |
| [praga_polnoc_2022](pabulib/selected/Poland_Warszawa_2022_Praga-Polnoc.pb) | 90 | 2,614 | 45 | 16 | 2,264 | 0 |
| [obszar_3_2019](pabulib/selected/Poland_Warszawa_2019_Obszar_3-Marymont-Potok-Zoliborz_Dziennikarski.pb) | 12 | 606 | 6 | 9 | 240 | 0 |
| [wola_2018](pabulib/selected/Poland_Warszawa_2018_Wola.pb) | 11 | 5,544 | 5 | 11 | 849 | 5 |
| [srodmiescie_2019](pabulib/selected/Poland_Warszawa_2019_Srodmiescie.pb) | 17 | 2,458 | 8 | 5 | 526 | 5 |
| [wilanow_2018](pabulib/selected/Poland_Warszawa_2018_Wilanow.pb) | 17 | 2,413 | 8 | 5 | 411 | 2 |
| [bemowo_2019](pabulib/selected/Poland_Warszawa_2019_Bemowo.pb) | 17 | 2,696 | 8 | 17 | 1,145 | 3 |
| [ochota_2019](pabulib/selected/Poland_Warszawa_2019_Ochota.pb) | 21 | 2,751 | 10 | 10 | 1,618 | 3 |

All ten files have zero empty ballots. Mean ballot size counts distinct approvals per voter. Attribute counts exclude missing values. Missing shares use all voters for `sex`, `age_group`, and `neighborhood`, and all projects for `primary_category`. An absent column has zero distinct values and missing share 1. The full selection table includes these statistics. [Selection CSV](selected.csv)

## Loading an election

Run from the repository root.

```python
from dataset.selection import load_selected

wola = load_selected("wola_2018")
print(wola.m, wola.n, wola.k)  # 11 5544 5
```

`dataset.selection.SELECTED` maps each key to a record with `file` and `reason`. `selected_path(key)` returns the bundled path. To inspect elections by directory, `scan_metadata("dataset/pabulib/selected")` returns one record per `.pb` file in filename order. It stops at the VOTES header and reports the location, year, ballot type, project and voter counts, and the boolean flags `has_age`, `has_sex`, `has_neighborhood`, `has_category`, `has_target`, and `has_beneficiaries`. A missing declared voter count is `None` in this scan.

`dataset.pabulib.read_pb(path)` reads the UTF-8 file with an optional BOM. It returns a `PabulibFile(meta, projects, votes, path)`. META keys and values are strings. Project and vote rows are dictionaries of strings in file order. CSV quoting preserves embedded semicolons, quotation marks, and newlines. Empty fields are empty strings.

`dataset.pabulib.to_instance(pb, k=...)` converts files with `vote_type=approval`. Project order determines the candidate indices, starting at zero. Candidate names are the project IDs as text, including any leading zeros. Each VOTES row contributes one voter in file order, even if their ballot is empty. Comma-separated project IDs form an approval set. Duplicate mentions count once. Unknown IDs and duplicate project definitions raise `ValueError`.

- `k="half"` (default) uses `m // 2`, following Boehmer, Glessen and Peters.
- `k="selected"` counts the projects marked as selected in the source file.
- An explicit integer chooses that many seats. Every mode requires `1 <= k <= m`. If a derived size is zero, supply a valid integer to load the election.

## Attributes and metadata

| Instance field | Conversion |
| --- | --- |
| Voter `sex` | Source value, with missing entries represented by `None`. |
| Voter `age_group` | Positive ages in completed years fall into `0-17`, `18-29`, `30-44`, `45-59`, or `60+`. Empty, zero, negative, and nonnumeric ages are missing. |
| Voter `neighborhood`, `voting_method` | Included when the corresponding column exists. Each field holds one value per voter, including neighborhood names containing commas. |
| Candidate `selected` | Boolean. The selected files use `1` and `0`. An absent or empty flag is false. |
| Candidate `primary_category` | First label in the source's comma-separated category list, or `None` for an empty list. |
| Candidate `category:<label>`, `beneficiaries:<label>` | One boolean field per observed label. Beneficiary labels come from `beneficiaries` when that column exists and otherwise from `target`. |

The converter trims surrounding whitespace and treats blank attribute values and the source's literal `None` as missing. Absent `sex` and `age` columns produce all-missing voter attributes.

`Instance.meta` carries the source metadata, including `source_file` (basename), `country`, `unit`, `subunit`, and the textual `instance` and `year`. Pabulib's `instance` supplies the year when a separate year is absent. `num_projects` and `num_votes` are integer counts from META, with observed row counts as a fallback during conversion. `budget` and `project_costs` preserve decimal amounts as source text. `official_votes` holds integer project totals. Both per-project tuples follow candidate order and use `None` for unreported entries. `empty_ballots` counts voters whose approval set is empty.

The dataset checks recompute every project's approval total and every column in the selection CSV from the bundled files. Run them with `python -m unittest tests.test_dataset -v`.
