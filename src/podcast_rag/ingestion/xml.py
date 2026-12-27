import re
import xml.etree.ElementTree as ET

from defusedxml import ElementTree as DET
from defusedxml.common import DefusedXmlException

from podcast_rag.errors import InputFormatError

ACTIVE_XML_PATTERN = re.compile(rb"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


def parse_xml(data: bytes, *, max_bytes: int = 5_000_000) -> ET.Element:
    if len(data) > max_bytes:
        raise InputFormatError(f"XML input exceeds the {max_bytes}-byte limit")
    if ACTIVE_XML_PATTERN.search(data):
        raise InputFormatError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        return DET.fromstring(data)
    except (ET.ParseError, DefusedXmlException) as exc:
        raise InputFormatError(f"Invalid XML: {exc}") from exc


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def child_text(element: ET.Element, name: str) -> str | None:
    for child in element:
        if local_name(child.tag) == name:
            text = (child.text or "").strip()
            return text or None
    return None
