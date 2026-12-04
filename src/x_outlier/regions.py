"""Regional profile definitions and transparent post-fetch regional tagging.

Because less than ~2% of X posts include exact geo coordinates, regional targeting
combines:
1. Language filter (`lang:`) on the official X search query.
2. Profile location / bio keyword matching after fetch.
3. Optional curated local accounts defined by the user in `regions.toml`.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from x_outlier.config import resolve_home_dir


@dataclass(frozen=True)
class RegionProfile:
    code: str
    name: str
    lang: str
    location_keywords: tuple[str, ...] = field(default_factory=tuple)
    curated_accounts: tuple[str, ...] = field(default_factory=tuple)


BUILTIN_REGIONS: dict[str, RegionProfile] = {
    "mx": RegionProfile(
        code="mx",
        name="México",
        lang="es",
        location_keywords=(
            "mexico",
            "méxico",
            "cdmx",
            "ciudad de mexico",
            "ciudad de méxico",
            "monterrey",
            "guadalajara",
            "jalisco",
            "nuevo leon",
            "nuevo león",
            "puebla",
            "queretaro",
            "querétaro",
            "tijuana",
            "merida",
            "mérida",
            "cancun",
            "cancún",
            "mx",
        ),
    ),
    "latam": RegionProfile(
        code="latam",
        name="Latinoamérica",
        lang="es",
        location_keywords=(
            "latam",
            "latinoamerica",
            "latinoamérica",
            "mexico",
            "méxico",
            "cdmx",
            "colombia",
            "bogota",
            "bogotá",
            "medellin",
            "medellín",
            "argentina",
            "buenos aires",
            "chile",
            "santiago",
            "peru",
            "perú",
            "lima",
            "uruguay",
            "montevideo",
            "ecuador",
            "quito",
            "costa rica",
            "panama",
            "panamá",
            "guatemala",
            "venezuela",
            "caracas",
            "bolivia",
            "paraguay",
            "dominicana",
        ),
    ),
    "co": RegionProfile(
        code="co",
        name="Colombia",
        lang="es",
        location_keywords=(
            "colombia",
            "bogota",
            "bogotá",
            "medellin",
            "medellín",
            "cali",
            "barranquilla",
            "cartagena",
            "bucaramanga",
        ),
    ),
    "ar": RegionProfile(
        code="ar",
        name="Argentina",
        lang="es",
        location_keywords=(
            "argentina",
            "buenos aires",
            "caba",
            "cordoba",
            "córdoba",
            "rosario",
            "mendoza",
            "la plata",
        ),
    ),
    "ve": RegionProfile(
        code="ve",
        name="Venezuela",
        lang="es",
        location_keywords=(
            "venezuela",
            "vzla",
            "caracas",
            "ccs",
            "maracaibo",
            "valencia, carabobo",
            "valencia, venezuela",
            "valencia, vzla",
            "valencia carabobo",
            "barquisimeto",
            "maracay",
            "ciudad guayana",
            "puerto ordaz",
            "san cristobal",
            "san cristóbal",
            "puerto la cruz",
            "lecheria",
            "lechería",
            "maturin",
            "maturín",
            "cumana",
            "cumaná",
            "barinas",
            "zulia",
            "carabobo",
            "aragua",
            "tachira",
            "táchira",
            "anzoategui",
            "anzoátegui",
            "isla de margarita",
        ),
    ),
    "es": RegionProfile(
        code="es",
        name="España",
        lang="es",
        location_keywords=(
            "españa",
            "espana",
            "spain",
            "madrid",
            "barcelona",
            "valencia, españa",
            "valencia, espana",
            "valencia, spain",
            "comunitat valenciana",
            "comunidad valenciana",
            "sevilla",
            "bilbao",
            "malaga",
            "málaga",
            "zaragoza",
        ),
    ),
    "us": RegionProfile(
        code="us",
        name="United States",
        lang="en",
        location_keywords=(
            "usa",
            "u.s.",
            "united states",
            "san francisco",
            "new york",
            "nyc",
            "austin",
            "seattle",
            "los angeles",
            "boston",
            "chicago",
            "miami",
            "california",
            "texas",
            "silicon valley",
        ),
    ),
    "uk": RegionProfile(
        code="uk",
        name="United Kingdom",
        lang="en",
        location_keywords=(
            "uk",
            "united kingdom",
            "london",
            "manchester",
            "edinburgh",
            "bristol",
            "england",
            "scotland",
        ),
    ),
    "global-es": RegionProfile(
        code="global-es",
        name="Español Global",
        lang="es",
        location_keywords=(),
    ),
    "global-en": RegionProfile(
        code="global-en",
        name="English Global",
        lang="en",
        location_keywords=(),
    ),
}


def load_regions(custom_file: Path | None = None) -> dict[str, RegionProfile]:
    """Return built-in regions merged with optional custom regions.toml overrides."""
    regions = dict(BUILTIN_REGIONS)
    if custom_file is not None:
        path = custom_file
    else:
        cwd_candidate = Path.cwd() / "regions.toml"
        path = cwd_candidate if cwd_candidate.exists() else resolve_home_dir() / "regions.toml"
    if not path.exists():
        return regions

    data = tomllib.loads(path.read_text(encoding="utf-8"))
    for code, raw in data.items():
        if not isinstance(raw, dict):
            continue
        code_norm = code.strip().lower()
        regions[code_norm] = RegionProfile(
            code=code_norm,
            name=str(raw.get("name", code_norm)),
            lang=str(raw.get("lang", "")),
            location_keywords=tuple(str(k).lower() for k in raw.get("location_keywords", [])),
            curated_accounts=tuple(
                str(a).lstrip("@").lower() for a in raw.get("curated_accounts", [])
            ),
        )
    return regions


def get_region(code: str, custom_file: Path | None = None) -> RegionProfile:
    regions = load_regions(custom_file)
    norm = code.strip().lower()
    if norm not in regions:
        available = ", ".join(sorted(regions))
        raise ValueError(f"Unknown region '{code}'. Available: {available}")
    return regions[norm]


def apply_region_to_query(query: str, region: RegionProfile | None) -> str:
    """Append transparent `lang:` filter if region specifies one and query doesn't already."""
    cleaned = query.strip()
    if region is None or not region.lang:
        return cleaned
    if "lang:" in cleaned.lower():
        return cleaned
    return f"({cleaned}) lang:{region.lang}"


def classify_region_match(
    *,
    region: RegionProfile | None,
    post_lang: str,
    author_username: str,
    author_location: str,
    author_description: str,
) -> str:
    """Classify how confidently a post/author matches the target region."""
    if region is None:
        return "untagged"

    uname = author_username.lstrip("@").lower()
    if uname and uname in region.curated_accounts:
        return "curated_account"

    haystack = f"{author_location} {author_description}".lower()
    if region.location_keywords:
        for kw in region.location_keywords:
            if re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", haystack):
                return "profile_location"

    if region.lang and post_lang.lower() == region.lang.lower():
        return "lang_only"

    return "mismatch"
