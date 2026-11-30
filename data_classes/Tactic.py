from dataclasses import dataclass, field


@dataclass(kw_only=True)
class Tactic:
    classification: str = ""
    category: str = ""
    level2_subcategory: str = ""
    level3_subcategory: str = ""
    tactic_id: str
    tactic: str
    mitigation_mechanisim: str
    mapped_weaknesses: str
    source_frameworks: list[str] = field(default_factory=list)
    white_paper_reference: list[str] = field(default_factory=list)
    blog_reference: list[str] = field(default_factory=list)
    research_paper_reference: list[str] = field(default_factory=list)
    references: list[str] = field(init=False)
    annotations: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.references = (
            self.source_frameworks
            + self.white_paper_reference
            + self.blog_reference
            + self.research_paper_reference
        )

    @staticmethod
    def _split_list(value: str, sep: str = ";") -> list[str]:
        return [item.strip() for item in value.split(sep) if item.strip()]

    @classmethod
    def from_row(cls, row: dict) -> "Tactic":
        return cls(
            classification=row["Classification"].strip(),
            category=row["Level 1 -  Category"].strip(),
            level2_subcategory=row["Level 2 -  Subcategory"].strip(),
            level3_subcategory=row["Level 3 -  Subcategory"].strip(),
            tactic=row["Level 4-  Subcategory"].strip(),
            tactic_id=row["Mitigation ID #"].strip(),
            mitigation_mechanisim=row["How It Is Used / Mitigation Mechanism"].strip(),
            mapped_weaknesses=row["Mapped Weaknesses"].strip(),
            source_frameworks=cls._split_list(row["Framework References"]),
            white_paper_reference=cls._split_list(row["White Paper Reference"]),
            blog_reference=cls._split_list(row["Blog Reference"]),
            research_paper_reference=cls._split_list(row["Research Paper Reference"]),
        )