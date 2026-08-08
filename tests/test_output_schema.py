"""Keeps src/orbitdesk_agent/schema.py honest against the supplied
data/output_schema.json - if the two ever drift (a field renamed/removed on
one side only), this test fails loudly instead of silently accepting
non-conformant output.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from orbitdesk_agent.schema import SupportResponse  # noqa: E402

DATA_DIR = Path(__file__).parent.parent / "data"


def test_required_fields_match_output_schema_json():
    spec = json.loads((DATA_DIR / "output_schema.json").read_text())
    spec_required = set(spec["required"])
    spec_properties = set(spec["properties"].keys())

    model_fields = set(SupportResponse.model_fields.keys())

    assert spec_required.issubset(model_fields), (
        f"output_schema.json requires {spec_required - model_fields} "
        "that SupportResponse does not define"
    )
    # Every property in the JSON schema should be representable on the model
    assert spec_properties.issubset(model_fields), (
        f"output_schema.json defines {spec_properties - model_fields} "
        "that SupportResponse does not define"
    )


def test_classification_enum_matches():
    spec = json.loads((DATA_DIR / "output_schema.json").read_text())
    spec_enum = set(spec["properties"]["classification"]["enum"])
    model_enum = set(SupportResponse.model_fields["classification"].annotation.__args__)
    assert spec_enum == model_enum
