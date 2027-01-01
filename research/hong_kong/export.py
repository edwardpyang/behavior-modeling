"""Turn the files of the contact survey into tables that NumPy can read. Run it once, outside the library's environment.

    uv run --no-project --with pyreadr python research/hong_kong/export.py SURVEY_FOLDER OUTPUT_FOLDER

The survey states no license, so keep both folders outside this repository.
"""

import sys
from pathlib import Path

import pyreadr


def main(survey: Path, output: Path) -> None:
    """Write contacts by person and day, trips and reported cases."""
    output.mkdir(parents=True, exist_ok=True)
    people = pyreadr.read_r(survey / "data/chk_part_contact_base.RData")["chk_part_base"]
    general = people[people["part_specialgroups_YN"] == 0]
    general[["part_id_unique", "date", "weekend", "part_age", "contact_number"]].to_csv(output / "contacts.csv", index=False)
    trips = pyreadr.read_r(survey / "data/data_octopus_relMobility.RData")["data_octopus_relmobility"]
    trips[["Date", "Octopus_Adult"]].to_csv(output / "trips.csv", index=False)
    cases = pyreadr.read_r(survey / "data/data_govtstat.RData")["data_govtstat_reportedcases"]
    cases[["Date", "numcases"]].to_csv(output / "cases.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
