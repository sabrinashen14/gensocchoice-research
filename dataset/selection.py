"""The ten bundled Warsaw elections and a header-only metadata scan."""

from collections import OrderedDict
from pathlib import Path

from method.core import Instance

from .pabulib import read_pb, to_instance
from .pabulib.loader import _metadata_record

__all__ = ["SELECTED", "selected_path", "load_selected", "scan_metadata"]

_SELECTED_DIR = Path(__file__).resolve().parent / "pabulib" / "selected"

SELECTED = OrderedDict(
    (key, {"file": f"Poland_Warszawa_{suffix}.pb", "reason": reason})
    for key, suffix, reason in (
        ("wysokie_okecie_2017", "2017_Wysokie_Okecie", "Wysokie Okecie case in Boehmer, Glessen and Peters."),
        ("ursynow_wp_2018", "2018_Ursynow_Wysoki_Poludniowy", "Ursynow case in Boehmer, Glessen and Peters."),
        ("praga_polnoc_2017", "2017_Praga-Polnoc", "Earlier Praga-Polnoc case in Boehmer, Glessen and Peters."),
        ("praga_polnoc_2022", "2022_Praga-Polnoc", "Later Praga-Polnoc case in Boehmer, Glessen and Peters."),
        ("obszar_3_2019", "2019_Obszar_3-Marymont-Potok-Zoliborz_Dziennikarski",
         "Obszar 3 case in Boehmer, Glessen and Peters."),
        ("wola_2018", "2018_Wola", "Eleven projects with voter neighborhoods for exact optimization."),
        ("srodmiescie_2019", "2019_Srodmiescie", "Neighborhoods and project categories among 17 projects."),
        ("wilanow_2018", "2018_Wilanow", "Seventeen projects with voter neighborhoods and some missing categories."),
        ("bemowo_2019", "2019_Bemowo", "Seventeen officially selected projects with voter neighborhoods."),
        ("ochota_2019", "2019_Ochota", "Twenty-one projects with voter neighborhoods for exact optimization."),
    )
)


def selected_path(name: str) -> Path:
    """Return the bundled file for a selection key."""
    return _SELECTED_DIR / SELECTED[name]["file"]


def load_selected(name: str, *, k: str | int = "half") -> Instance:
    """Convert a bundled election using the requested committee size."""
    return to_instance(read_pb(selected_path(name)), k=k)


def scan_metadata(directory: str | Path) -> list[dict]:
    """List META counts and optional columns in filename order, stopping at the VOTES header."""
    return [_metadata_record(path) for path in sorted(Path(directory).glob("*.pb")) if path.is_file()]
