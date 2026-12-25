"""Check the full table presentation against hashes from the manuscript."""

import base64
import hashlib
import json
import re
import zlib
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree as XML

from analysis.tables import build, LABELS, ROOT


def test_cell_values():
    expected = json.loads(Path(__file__).with_name("table_sha256.json").read_text())
    tables, _ = build()
    actual = {
        k: hashlib.sha256(
            json.dumps(group, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest()
        for k, group in tables.items()
    }
    assert actual == expected
    assert sum(len(row) for group in tables.values() for row in group) == 2803


def test_registered_relation_parameters():
    import numpy as np
    from priorbridge.protocol import configuration, construct

    models = (
        "unified_graph_identity_bce",
        "unified_graph_prior_only_bce",
        "v1_lsr_bce",
        "unified_graph_dynamic_only_bce",
        "priorbridge_v2_static_anchor_bce",
    )
    rows = build()[0]["1"][1:]
    prior = np.full((6, 6), 0.2, dtype=np.float32)
    np.fill_diagonal(prior, 0)
    for model_id, row in zip(models, rows, strict=True):
        model = construct(model_id, prior, configuration(model_id=model_id), seed=43)
        assert sum(p.numel() for p in model.parameters()) == int(
            row[-1].replace(",", "")
        )
        del model


def test_reported_sign_sensitivity():
    _, check = build()
    assert check["extreme"] == 2 and check["patterns"] == 32
    assert check["retrospective_two_sided_p"] == 0.0625


def test_scoring_template():
    template = XML.parse(ROOT / "artwork/Figure1_template.drawio")
    values = [z.get("value") for z in template.iter("mxCell") if z.get("value")]
    i = values.index("Crack")
    scores = values[i : i + 24]
    assert scores[0::4] == list(LABELS)
    assert values[i + 24] == "Exact-set score"
    assert (
        [str(int(scores[1::4] == scores[j::4])) for j in (2, 3)]
        == values[i + 25 : i + 27]
        == ["1", "0"]
    )


def test_vector_only_diagrams():
    diagrams = sorted((ROOT / "artwork").glob("*.drawio"))
    assert len(diagrams) == 2
    for file in diagrams:
        xml = file.read_text(encoding="utf-8")
        assert not re.search(
            r"data:|base64|https?://|image=|image_\d+|file:/|\.png|\.jpe?g|href=",
            xml,
            re.I,
        )
        XML.fromstring(xml)
        forms = re.findall(r"stencil\((.*?)\)", xml)
        assert len(forms) == (67 if file.name == "Figure2.drawio" else 0)
        for form in forms:
            stencil = unquote(zlib.decompress(base64.b64decode(form), -15).decode())
            assert {z.tag for z in XML.fromstring(stencil).iter()} <= {
                "shape",
                "foreground",
                "path",
                "move",
                "line",
                "close",
                "fillstroke",
            }
