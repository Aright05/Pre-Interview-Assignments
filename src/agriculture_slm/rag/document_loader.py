"""Document loader for PDF and plain text agricultural extension documents."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pypdf import PdfReader

from agriculture_slm.preprocessing.language_detector import detect_language
from agriculture_slm.preprocessing.unicode_normalizer import normalize_text
from agriculture_slm.rag.schemas import DocumentSourceMetadata

logger = logging.getLogger(__name__)


class LoadedPage:
    """Represents a loaded page or section from an agricultural document."""

    def __init__(
        self,
        text: str,
        metadata: DocumentSourceMetadata,
        page_number: Optional[int] = None,
        is_empty: bool = False,
    ):
        self.text = text
        self.metadata = metadata
        self.page_number = page_number
        self.is_empty = is_empty


class DocumentLoader:
    """Loads and standardizes public agricultural advisory documents with metadata tracking."""

    def __init__(
        self,
        metadata_csv_path: Optional[str | Path] = None,
    ):
        self.metadata_registry: Dict[str, Dict[str, str]] = {}
        if metadata_csv_path:
            self._load_metadata_csv(Path(metadata_csv_path))

    def _load_metadata_csv(self, csv_path: Path) -> None:
        """Reads data_sources.csv to populate official document metadata."""
        if not csv_path.exists():
            logger.warning("Metadata CSV %s does not exist.", csv_path)
            return

        try:
            with open(csv_path, mode="r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    fname = row.get("file_name", "").strip()
                    did = row.get("dataset_id", "").strip()
                    if fname and fname != "NOT_DOWNLOADED":
                        self.metadata_registry[fname.lower()] = row
                    if did:
                        self.metadata_registry[did.lower()] = row
        except Exception as e:
            logger.error("Failed to read metadata CSV %s: %s", csv_path, e)

    def _resolve_metadata(self, file_path: Path) -> DocumentSourceMetadata:
        """Resolves metadata from data_sources.csv or creates a conservative descriptor."""
        fname = file_path.name.lower()
        row = self.metadata_registry.get(fname, {})

        doc_id = row.get("dataset_id") or file_path.stem.upper()
        title = row.get("dataset_name") or file_path.stem.replace("_", " ").title()
        org = row.get("source_organization") or "Official Agricultural Authority (ICAR/KVK)"
        source_url = row.get("source_url") or f"file:///{file_path.as_posix()}"
        lang = row.get("language") or "en"
        pub_date = row.get("original_publication_date")
        if pub_date in ("UNKNOWN", "", None):
            pub_date = None
        coll_date = row.get("download_date") or "2026-11-29"
        licence = row.get("licence")
        if licence in ("UNKNOWN", "", None):
            licence = None

        return DocumentSourceMetadata(
            document_id=doc_id,
            document_title=title,
            organization=org,
            source_url_or_ref=source_url,
            language=lang,
            publication_date=pub_date,
            collection_date=coll_date,
            licence=licence,
        )

    def load_pdf(self, file_path: str | Path) -> List[LoadedPage]:
        """Loads a PDF file, extracting text page-by-page with Unicode normalization."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")

        base_metadata = self._resolve_metadata(path)
        pages: List[LoadedPage] = []

        try:
            reader = PdfReader(path)
        except Exception as e:
            logger.error("Failed to open PDF %s: %s", path, e)
            return []

        total_pages = len(reader.pages)
        if total_pages == 0:
            logger.warning("PDF %s contains 0 pages.", path)
            return []

        for idx, page in enumerate(reader.pages):
            page_num = idx + 1
            try:
                raw_text = page.extract_text() or ""
            except Exception as e:
                logger.warning("Error extracting text from page %d of %s: %s", page_num, path, e)
                raw_text = ""

            norm_text = normalize_text(raw_text).strip()
            is_empty = len(norm_text) == 0

            page_meta = base_metadata.model_copy()
            page_meta.page = page_num

            # Detect language if text is available, falling back to document registry language
            if not is_empty:
                res = detect_language(norm_text[:500])
                det_lang = res.language if hasattr(res, "language") else str(res)
                if det_lang not in ("unknown", "mixed"):
                    page_meta.language = det_lang
                elif base_metadata.language and base_metadata.language != "en":
                    page_meta.language = base_metadata.language

            pages.append(
                LoadedPage(
                    text=norm_text,
                    metadata=page_meta,
                    page_number=page_num,
                    is_empty=is_empty,
                )
            )

        return pages

    def load_text_file(self, file_path: str | Path) -> List[LoadedPage]:
        """Loads a plain text (.txt) file with Unicode normalization."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Text file not found: {path}")

        base_metadata = self._resolve_metadata(path)

        raw_text = ""
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                raw_text = path.read_text(encoding=enc)
                break
            except UnicodeDecodeError:
                continue

        norm_text = normalize_text(raw_text).strip()
        is_empty = len(norm_text) == 0

        page_meta = base_metadata.model_copy()
        page_meta.page = 1

        if not is_empty:
            res = detect_language(norm_text[:500])
            det_lang = res.language if hasattr(res, "language") else str(res)
            if det_lang not in ("unknown", "mixed"):
                page_meta.language = det_lang
            elif base_metadata.language:
                page_meta.language = base_metadata.language

        return [
            LoadedPage(
                text=norm_text,
                metadata=page_meta,
                page_number=1,
                is_empty=is_empty,
            )
        ]

    def load_directory(self, dir_path: str | Path) -> List[LoadedPage]:
        """Loads all supported documents (.pdf, .txt) from a directory."""
        path = Path(dir_path)
        if not path.exists() or not path.is_dir():
            raise NotADirectoryError(f"Directory not found: {path}")

        all_pages: List[LoadedPage] = []
        for file in sorted(path.iterdir()):
            if file.suffix.lower() == ".pdf":
                all_pages.extend(self.load_pdf(file))
            elif file.suffix.lower() == ".txt":
                all_pages.extend(self.load_text_file(file))

        return all_pages
