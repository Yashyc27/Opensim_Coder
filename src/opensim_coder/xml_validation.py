from io import BytesIO
from dataclasses import dataclass, field

from lxml import etree

from .config import MAX_XML_BYTES, MAX_XSD_BYTES


@dataclass
class ValidationResult:
    well_formed: bool
    schema_valid: bool | None
    root_element: str | None = None
    element_count: int = 0
    open_sim_model_found: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.well_formed and self.schema_valid is not False and not self.errors


def _secure_parser() -> etree.XMLParser:
    return etree.XMLParser(
        resolve_entities=False,
        no_network=True,
        load_dtd=False,
        recover=False,
        huge_tree=False,
        remove_comments=False,
    )


def _error_messages(error_log) -> list[str]:
    return [
        f"Line {entry.line}, column {entry.column}: {entry.message}"
        for entry in error_log
        if entry.level_name in {"ERROR", "FATAL"}
    ]


def validate_xml(xml_bytes: bytes, xsd_bytes: bytes | None = None) -> ValidationResult:
    """Check XML well-formedness and optionally validate it against a supplied XSD."""
    if not xml_bytes:
        return ValidationResult(False, None, errors=["The XML file is empty."])
    if len(xml_bytes) > MAX_XML_BYTES:
        return ValidationResult(
            False,
            None,
            errors=[f"XML exceeds the {MAX_XML_BYTES // (1024 * 1024)} MB upload limit."],
        )
    if xsd_bytes is not None and len(xsd_bytes) > MAX_XSD_BYTES:
        return ValidationResult(
            False,
            None,
            errors=[f"XSD exceeds the {MAX_XSD_BYTES // (1024 * 1024)} MB upload limit."],
        )

    try:
        tree = etree.parse(BytesIO(xml_bytes), parser=_secure_parser())
    except (etree.XMLSyntaxError, ValueError) as exc:
        details = _error_messages(exc.error_log) if isinstance(exc, etree.XMLSyntaxError) else []
        return ValidationResult(
            False,
            None,
            errors=details or [str(exc)],
        )

    root = tree.getroot()
    root_name = etree.QName(root).localname
    elements = [element for element in root.iter() if isinstance(element.tag, str)]
    model_found = any(etree.QName(element).localname == "Model" for element in elements)
    warnings: list[str] = []
    errors: list[str] = []
    schema_valid: bool | None = None

    if xsd_bytes is None:
        warnings.append(
            "Only XML well-formedness and basic OpenSim structure were checked. "
            "No XSD was supplied, so formal schema validation was not performed."
        )
    else:
        try:
            schema_tree = etree.parse(BytesIO(xsd_bytes), parser=_secure_parser())
            schema = etree.XMLSchema(schema_tree)
            schema.assertValid(tree)
            schema_valid = True
        except (etree.XMLSyntaxError, etree.XMLSchemaParseError, etree.DocumentInvalid, ValueError) as exc:
            schema_valid = False
            errors = _error_messages(exc.error_log) if hasattr(exc, "error_log") else []
            if not errors:
                errors = [str(exc)]

    if root_name not in {"OpenSimDocument", "Model"}:
        warnings.append(
            f"Root element is <{root_name}>. Common OpenSim model documents use <OpenSimDocument> or <Model>; verify this file is the intended artifact."
        )
    if not model_found:
        warnings.append("No <Model> element was found. The document may be valid XML but not a complete OpenSim model file.")

    return ValidationResult(
        well_formed=True,
        schema_valid=schema_valid,
        root_element=root_name,
        element_count=len(elements),
        open_sim_model_found=model_found,
        errors=errors,
        warnings=warnings,
    )
