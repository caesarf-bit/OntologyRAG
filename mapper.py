import csv, constants

from pathlib import Path
from data_classes.Weakness import Weakness
from data_classes.Tactic import Tactic
from data_classes.Annotation import Annotation
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

llm = constants.chat_model_advanced

WEAKNESS_CODE="Weakness"
TACTIC_CODE="Mitigation Tactic"

# Headers for the newely generated .csv files (Ontologies + Annotation)

WEAKNESSES_FILE_HEADERS = [
    "Weakness ID",
    "Weakness",
    "Description",
    "Exploitation Example",
    "Annotations",
]

TACTICS_FILE_HEADERS = [
    "Tactic ID",
    "Tactic",
    "Mitigation Mechanisim",
    "Mapped Weaknesses",
    "Annotations",
]

def initialize_environment():
     
    weaknesses_csv_files = sorted(constants.ontology_weaknesses_directory.glob("*.csv"))

    tactics_csv_files = sorted(constants.ontology_tactics_directory.glob("*.csv"))

    annotations_file = constants.annotations_file

    return weaknesses_csv_files, tactics_csv_files, annotations_file

def map_matching_annotations(weaknesses_csv_files: list[Path], tactics_csv_files: list[Path], annotations_file: Path):
    map_matching_annotations_to_weaknesses(weaknesses_csv_files, annotations_file)
    map_matching_annotations_to_tactics(tactics_csv_files, annotations_file)

def load_entries(file_path: Path, code: str):
    with open(file_path, newline="", encoding="cp1252") as f:
        reader = csv.DictReader(f)
        if code == WEAKNESS_CODE:
            return [Weakness.from_row(row) for row in reader]
        elif code == TACTIC_CODE:
            return [Tactic.from_row(row) for row in reader]

def filter_annotations(code: str, references: list[str], annotations_file: Path) -> list[Annotation]:

    annotations: list[Annotation] = []

    with open(annotations_file, newline="", encoding="cp1252") as f:
        for row in csv.DictReader(f):
            annotation = Annotation.from_row(row)

            if annotation.code != code or not any(annotation.document_name in ref for ref in references):
                continue

            annotations.append(annotation)

    return annotations

def find_matching_annotations_for_weakness(candidate_annotations: list[Annotation], weakness: Weakness):

    try:
        
        # Build the text prompt
        prompt_text = f"""Find the matching annotations to the following security weakness:

        Weakness name:\n
        {weakness.weakness}\n"""

        if weakness.subcategory != "":
            prompt_text += f"""\nCategory:\n
            {weakness.category} -> {weakness.subcategory}\n"""
        else:
            prompt_text += f"""\nCategory:\n
            {weakness.category}\n"""

        prompt_text += f"""
        \nDescription:\n
        {weakness.description}\n
        \nExploitation example:\n
        {weakness.exploitation_example}\n

        CANDIDATE ANNOTATIONS:\n"""

        for i, annotation in enumerate(candidate_annotations, start=1):
            prompt_text += f"""
            \nANNOTATION #{i}
            ID: {annotation.annotation_id}\n
            Segment: {annotation.segment}\n
            Security Document: {annotation.alternative_document_name}\n\n            
            """

        message_content = [{"type": "text", "text": prompt_text}]
        
        # Send to AI and get response
        system_message = SystemMessage(
            content="""You are a helpful assistant. You are given an AI architectural security weakness and a number of annotations extracted from several security documents.
            Your task is to respond ONLY with the ID(s) of the annotation(s) that match the given weakness. Nothing else.
            Once you have identified the matching annotations, order them from most to least relevant to the weakness, so the first annotation is the one that most directly supports or describes that weakness. If two annotations are equally relevant, keep their original order.
            
            Rules:
            - Only use IDs that appear in the candidate annotations. Never output an ID that is not there.
            - Do all of your reasoning silently. Do not explain, correct yourself, or show drafts.
            - Output exactly one line: the IDs separated by commas, with no other text.
            - Do not repeat an ID.
            
            Example output: A-XXXX, A-YYYY"""
        )

        message = HumanMessage(content=message_content)

        response = llm.invoke([system_message, message])

        # return as a list
        return [x.strip() for x in response.content.split(",")]
    
    except Exception as e:
        return f"❌ Matching Annotations Failure: {e}"

def find_matching_annotations_for_tactic(candidate_annotations: list[Annotation], tactic: Tactic):

    try:
        
        # Build the text prompt
        prompt_text = f"""Find the matching annotations to the following security mitigation tactic:

        Tactic name:\n
        {tactic.tactic}\n"""

        if tactic.level3_subcategory != "":
            prompt_text += f"""\nCategory:\n
            {tactic.classification} -> {tactic.category} -> {tactic.level2_subcategory} -> {tactic.level3_subcategory}\n"""
        else:
            prompt_text += f"""\nCategory:\n
            {tactic.classification} -> {tactic.category} -> {tactic.level2_subcategory}\n"""

        prompt_text += f"""
        \nMitigation Mechanisim:\n
        {tactic.mitigation_mechanisim}\n

        CANDIDATE ANNOTATIONS:\n"""

        for i, annotation in enumerate(candidate_annotations, start=1):
            prompt_text += f"""
            \nANNOTATION #{i}
            ID: {annotation.annotation_id}\n
            Segment: {annotation.segment}\n
            Security Document: {annotation.alternative_document_name}\n\n            
            """

        message_content = [{"type": "text", "text": prompt_text}]
        
        # Send to AI and get response
        system_message = SystemMessage(
            content="""You are a helpful assistant. You are given an AI architectural security mitigation tactic and a number of annotations extracted from several security documents.
            Your task is to respond ONLY with the ID(s) of the annotation(s) that match the given mitigation tactic. Nothing else.
            Once you have identified the matching annotations, order them from most to least relevant to the mitigation tactic, so the first annotation is the one that most directly supports or describes that tactic. If two annotations are equally relevant, keep their original order.
            
            Rules:
            - Only use IDs that appear in the candidate annotations. Never output an ID that is not there.
            - Do all of your reasoning silently. Do not explain, correct yourself, or show drafts.
            - Output exactly one line: the IDs separated by commas, with no other text.
            - Do not repeat an ID.
            
            Example output: A-XXXX, A-YYYY"""
        )
        
        message = HumanMessage(content=message_content)

        response = llm.invoke([system_message, message])

        # return as a list
        return [x.strip() for x in response.content.split(",")]
    
    except Exception as e:
        return f"❌ Matching Annotations Failure: {e}"

def append_annotations_for_weakness(matching_annotations: list[str], weakness: Weakness):

    weakness_to_store = Weakness(
        weakness_id=weakness.weakness_id,
        weakness=weakness.weakness,
        description=weakness.description,
        exploitation_example=weakness.exploitation_example,
        annotations=matching_annotations
    )

    path = constants.weaknesses_ontology_annotations_file
    write_header = not path.exists() or path.stat().st_size == 0

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(WEAKNESSES_FILE_HEADERS)
        writer.writerow([
            weakness_to_store.weakness_id,
            weakness_to_store.weakness,
            weakness_to_store.description,
            weakness_to_store.exploitation_example,
            "; ".join(weakness_to_store.annotations),
        ])

def append_annotations_for_tactic(matching_annotations: list[str], tactic: Tactic):

    tactic_to_store = Tactic(
        tactic_id=tactic.tactic_id,
        tactic=tactic.tactic,
        mitigation_mechanisim=tactic.mitigation_mechanisim,
        mapped_weaknesses=tactic.mapped_weaknesses,
        annotations=matching_annotations
    )

    path = constants.tactics_ontology_annotations_file
    write_header = not path.exists() or path.stat().st_size == 0

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(TACTICS_FILE_HEADERS)
        writer.writerow([
            tactic_to_store.tactic_id,
            tactic_to_store.tactic,
            tactic_to_store.mitigation_mechanisim,
            tactic_to_store.mapped_weaknesses,
            "; ".join(tactic_to_store.annotations),
        ])

def map_matching_annotations_to_weaknesses(csv_files: list[Path], annotations_file: Path):
    for i, path in enumerate(csv_files, start=1):
        print("\n" + "-" * 50)
        print(f"📄 Loading File {i}/{len(csv_files)}: {path.name}")
        print("-" * 50)
        weaknesses = load_entries(path, WEAKNESS_CODE)
        print(f"✅ Finished loading {path.name}")
        for weakness in weaknesses:
            print("\n" + "-" * 50)
            print(f"📄 Filtering Annotations for {weakness.weakness}")
            print("-" * 50)
            candidate_annotations = filter_annotations(WEAKNESS_CODE, weakness.references, annotations_file)
            print(f"✅ Finished annotations filtering")
            print("\n" + "-" * 50)
            print(f"📄 Looking for Matching Annotations for {weakness.weakness}")
            print("-" * 50)
            matching_annotations = find_matching_annotations_for_weakness(candidate_annotations, weakness)
            print(matching_annotations)
            print(f"✅ Done looking for matching annotations")
            print("\n" + "-" * 50)
            print(f"📄 Appending Annotations for {weakness.weakness}")
            print("-" * 50)
            # Append and store new file
            append_annotations_for_weakness(matching_annotations, weakness)
            print(f"✅ Finished appending annotations")

def map_matching_annotations_to_tactics(csv_files: list[Path], annotations_file: Path):
    for i, path in enumerate(csv_files, start=1):
        print("\n" + "-" * 50)
        print(f"📄 Loading File {i}/{len(csv_files)}: {path.name}")
        print("-" * 50)
        tactics = load_entries(path, TACTIC_CODE)
        print(f"✅ Finished loading {path.name}")
        for tactic in tactics:
            print("\n" + "-" * 50)
            print(f"📄 Filtering Annotations for {tactic.tactic}")
            print("-" * 50)
            candidate_annotations = filter_annotations(TACTIC_CODE, tactic.references, annotations_file)
            print(f"✅ Finished annotations filtering")
            print("\n" + "-" * 50)
            print(f"📄 Looking for Matching Annotations for {tactic.tactic}")
            print("-" * 50)
            matching_annotations = find_matching_annotations_for_tactic(candidate_annotations, tactic)
            print(matching_annotations)
            print(f"✅ Done looking for matching annotations")
            print("\n" + "-" * 50)
            print(f"📄 Appending Annotations for {tactic.tactic}")
            print("-" * 50)
            # Append and store new file
            append_annotations_for_tactic(matching_annotations, tactic)
            print(f"✅ Finished appending annotations")

if __name__ == "__main__":

    # Setup
    weaknesses_csv_files, tactics_csv_files, annotations_file = initialize_environment()

    # Map annotations to weaknesses and tactics
    map_matching_annotations(weaknesses_csv_files, tactics_csv_files, annotations_file)