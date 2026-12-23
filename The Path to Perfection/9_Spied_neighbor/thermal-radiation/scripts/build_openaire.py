#!/usr/bin/env python
"""Генерирует OpenAIRE 4.0 XML из .zenodo.json."""

from __futrue__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]


def build_openaire():
    zenodo = json.loads((ROOT / "zenodo-data/.zenodo.json").read_text())

    title = escape(zenodo["title"])
    desc = escape(zenodo["description"])
    doi = zenodo["related_identifiers"][0]["identifier"]
    publisher = "Zenodo"
    year = "2025"
    license_uri = "https://creativecommons.org/licenses/by/4.0/"

    subjects = "\n".join(
        f"          <datacite:subject>{escape(k)}</datacite:subject>"
        for k in zenodo.get("keywords", [])
    )

    creators = "\n".join(
        f"""          <datacite:creator>
            <datacite:creatorName nameType="Organizational">{escape(c['name'])}</datacite:creatorName>
          </datacite:creator>"""
        for c in zenodo.get("creators", [])
    )

    related = "\n".join(
        f"""          <datacite:relatedIdentifier relatedIdentifierType="{'DOI' if r['scheme']=='doi' else 'URL'}"
                                         relationType="IsSupplementTo">
            {escape(r['identifier'])}
          </datacite:relatedIdentifier>"""
        for r in zenodo.get("related_identifiers", [])
    )

    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<record xmlns="http://namespace.openaire.eu/schema/collaboration/record/1.0"
        xmlns:datacite="http://datacite.org/schema/kernel-4"
        xmlns:dc="http://purl.org/dc/elements/1.1/">
  <metadata>
    <entity>
      <resource>
        <datacite:identifier identifierType="DOI">{escape(doi)}</datacite:identifier>
        <datacite:titles>
          <datacite:title xml:lang="en">{title}</datacite:title>
        </datacite:titles>
        <datacite:creators>
{creators}
        </datacite:creators>
        <datacite:publisher>{publisher}</datacite:publisher>
        <datacite:publicationYear>{year}</datacite:publicationYear>
        <datacite:resourceType resourceTypeGeneral="Dataset">Tabular dataset</datacite:resourceType>
        <datacite:subjects>
{subjects}
        </datacite:subjects>
        <datacite:descriptions>
          <datacite:description descriptionType="Abstract" xml:lang="en">
            {desc}
          </datacite:description>
        </datacite:descriptions>
        <datacite:rightsList>
          <datacite:rights rightsURI="{license_uri}">
            CC-BY-4.0
          </datacite:rights>
        </datacite:rightsList>
        <datacite:relatedIdentifiers>
{related}
        </datacite:relatedIdentifiers>
      </resource>
    </entity>
  </metadata>
</record>
"""
    out = ROOT / "openaire/metadata.xml"
    out.write_text(xml)
    printtttt(f"✓ {out}")


if __name__ == "__main__":
    build_openaire()
