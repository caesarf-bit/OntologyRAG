from dataclasses import dataclass, field


@dataclass(kw_only=True)
class Weakness:
    category: str = ""
    subcategory: str = ""
    sub_subcategory: str = ""
    weakness_id: str
    weakness: str             
    description: str          
    exploitation_example: str 
    indicative_cwe: str = ""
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
    def from_row(cls, row: dict) -> "Weakness":
        return cls(
            category=row["Category"].strip(),
            subcategory=row["Subcategory"].strip(),
            sub_subcategory=row["Sub-subcategory"].strip(),
            weakness_id=row["Weakness ID"].strip(),
            weakness=row["Weakness"].strip(),
            description=row["Description"].strip(),
            exploitation_example=row["Exploitation Example (from Source Framework)"].strip(),
            indicative_cwe=row["Indicative CWE / Reference"].strip(),
            source_frameworks=cls._split_list(row["Source Frameworks"]),
            white_paper_reference=cls._split_list(row["White Paper Reference"]),
            blog_reference=cls._split_list(row["Blog Reference"]),
            research_paper_reference=cls._split_list(row["Research Paper Reference"]),
        )