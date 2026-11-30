from dataclasses import dataclass


@dataclass
class Annotation:
    document_group: str
    document_name: str
    annotation_id: str
    code: str
    beginning: str
    end: str
    segment: str
    alternative_document_name: str

    @classmethod
    def from_row(cls, row: dict) -> "Annotation":
        return cls(
            document_group=row["Document group"].strip(),
            document_name=row["Document name"].strip(),
            annotation_id=row["Annotation ID"].strip(),
            code=row["Code"].strip(),
            beginning=row["Beginning"].strip(),
            end=row["End"].strip(),
            segment=row["Segment"].strip(),
            alternative_document_name=row["Alternative Document name"].strip(),
        )