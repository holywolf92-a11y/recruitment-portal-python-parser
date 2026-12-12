"""
Unified document split & classification.

OCR-first classification:
- Primary: Google Vision OCR for page text.
- Classification: deterministic rules over OCR text.
- Textract/OpenAI are not required for the normal split path.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
from typing import Any, Optional

from extract_photos_v2 import extract_embedded_image_candidates_from_pdf_page

logger = logging.getLogger(__name__)

GOOGLE_APPLICATION_CREDENTIALS_JSON = os.getenv("GOOGLE_APPLICATION_CREDENTIALS_JSON", "")
GOOGLE_VISION_API_KEY = os.getenv("GOOGLE_VISION_API_KEY", "")
GOOGLE_VISION_ENABLED = bool(GOOGLE_APPLICATION_CREDENTIALS_JSON or GOOGLE_VISION_API_KEY)

try:
    from textract_layout import (
        aws_configured,
        detect_engine,
        get_blocks_from_image,
        cluster_blocks_to_regions,
        validate_no_overlap,
        crop_image_to_region,
    )
except ImportError:
    aws_configured = lambda: False
    detect_engine = None
    get_blocks_from_image = None
    cluster_blocks_to_regions = None
    validate_no_overlap = None
    crop_image_to_region = None

CONFIDENCE_THRESHOLD = 0.88
DOC_CATEGORIES = [
    "cv_resume", 
    "passport", 
    "cnic", 
    "driving_license", 
    "police_character_certificate",
    "educational_documents",
    "experience_certificates",
    "navttc_reports",
    "certificates",  # Professional/IT certifications ONLY
    "contracts", 
    "medical_reports", 
    "photos", 
    "other_documents",
]

def normalize_doc_type(category: str) -> str:
    """
    Normalize category to canonical doc_type.
    Maps variations to canonical types for new categories.
    """
    if not category:
        return "other_documents"
    
    category_lower = category.lower().strip()
    
    # Map variations to canonical types
    normalization_map = {
        # CNIC / National ID
        "national_id": "cnic",
        "id_card": "cnic",
        "nid": "cnic",
        
        # Driving License
        "driving_license": "driving_license",
        "drivers_license": "driving_license",
        "driver_license": "driving_license",
        "drivers_licence": "driving_license",
        "driving_licence": "driving_license",
        "dl": "driving_license",
        
        # Police Certificate
        "character_certificate": "police_character_certificate",
        "police_clearance": "police_character_certificate",
        "pcc": "police_character_certificate",
        "character_clearance": "police_character_certificate",
        "police_certificate": "police_character_certificate",
        
        # Educational Documents
        "degree": "educational_documents",
        "diploma": "educational_documents",
        "transcript": "educational_documents",
        "marksheet": "educational_documents",
        "academic_certificate": "educational_documents",
        "educational_certificate": "educational_documents",
        "university_degree": "educational_documents",
        "college_diploma": "educational_documents",
        
        # Experience Certificates
        "experience_certificate": "experience_certificates",
        "employment_certificate": "experience_certificates",
        "experience_letter": "experience_certificates",
        "service_certificate": "experience_certificates",
        "employment_letter": "experience_certificates",
        "work_reference": "experience_certificates",
        
        # NAVTTC Reports
        "navttc": "navttc_reports",
        "navtic": "navttc_reports",
        "nvtc": "navttc_reports",
        "navttc_certificate": "navttc_reports",
        "vocational_certificate": "navttc_reports",
        "trade_certificate": "navttc_reports",
        "technical_training": "navttc_reports",
        
        # Professional Certificates
        "professional_certificate": "certificates",
        "skill_certificate": "certificates",
        "it_certificate": "certificates",
    }
    
    # Check if category needs normalization
    if category_lower in normalization_map:
        return normalization_map[category_lower]
    
    # Return as-is if it's already a canonical type
    if category_lower in DOC_CATEGORIES:
        return category_lower
    
    # Default fallback
    return "other_documents"

VISION_PROMPT = """You are a document classification and identity extraction AI. Analyze this SINGLE page image and provide:

CRITICAL CV vs STANDALONE DOCUMENT RULE:
- If the page is clearly part of a CV/resume (sections like Education/Experience/Skills/Languages, bullet lists, job history, profile summary, tables of responsibilities), classify as "cv_resume".
- Do NOT classify a CV page as "educational_documents" just because it mentions degrees/schools/CGPA.
- Do NOT classify a CV page as "experience_certificates" just because it lists employers/job titles.
- Only use "educational_documents" when the page is an official standalone credential (degree/transcript/marksheet) with institution header, stamps/seals, signatures, roll/registration numbers, or transcript-style course/grades table.
- Only use "experience_certificates" when the page is an official employer letter/certificate (letterhead, “To whom it may concern”, “This is to certify…”, dates of employment, stamp/signature).

1. Document category (choose ONE - BE SPECIFIC):
   
   🎓 EDUCATIONAL DOCUMENTS (academic qualifications):
   - educational_documents: University degrees (BSc, MSc, BA, MA, PhD), college diplomas, 
     academic transcripts, marksheets, school certificates, graduation certificates
   
   👷 NAVTTC VOCATIONAL REPORTS (government technical training):
   - navttc_reports: NAVTTC certificates, NAVTIC training reports, NVTC vocational certificates,
     government technical training, trade test certificates, skill development from NAVTTC
   
   💼 EXPERIENCE CERTIFICATES (employment proof):
   - experience_certificates: Employment certificates, experience letters, service certificates,
     work reference letters, relieving letters, employment verification, NOC from employer
   
   👮 POLICE CLEARANCE:
   - police_character_certificate: Police clearance certificate, character certificate,
     background check, PCC, police verification
   
   📜 PROFESSIONAL CERTIFICATES (skill/industry certifications):
   - certificates: CCNA, AWS, PMP, Microsoft certifications, Cisco certifications,
     professional licenses, industry skill certifications, IT certifications
     (NOT academic degrees, NOT NAVTTC, NOT employment letters)
   
   📄 OTHER CATEGORIES:
   - cv_resume: CV, resume, curriculum vitae
   - passport: Passport copy, passport scan
   - cnic: Pakistani CNIC (National ID Card)
   - driving_license: Driving license or driver's license
   - contracts: Employment contracts, offer letters, agreements
   - medical_reports: Medical test reports, health certificates, fitness certificates
   - photos: Passport photos, ID photos
   - other_documents: Any other document type

2. Confidence score (0.0 to 1.0) for the category classification.

3. Extract ALL identity fields from the document:
   - name, father_name, cnic, passport_no, email, phone
   - date_of_birth, document_number, nationality
   - passport_expiry, expiry_date, issue_date, place_of_issue
   
   CRITICAL NATIONALITY RULES:
   - If document category is "cnic" (Pakistani CNIC), nationality MUST be "Pakistani"
   - If document category is "passport" AND passport_no starts with "PA" or "AB", nationality MUST be "Pakistani"
   - Extract nationality ONLY from explicit "Nationality:" or "Citizenship:" fields
   - Do NOT extract nationality from work experience locations or country_of_interest
   - For CVs: If you see "Worked in Saudi Arabia", that is NOT nationality - that's work location

Return ONLY valid JSON:
{
  "category": "category_name",
  "confidence": 0.95,
  "extracted_identity": {
    "name": "string or null",
    "father_name": "string or null",
    "cnic": "string or null",
    "passport_no": "string or null",
    "email": "string or null",
    "phone": "string or null",
    "date_of_birth": "string or null",
    "document_number": "string or null",
    "nationality": "string or null",
    "passport_expiry": "string or null",
    "expiry_date": "string or null",
    "issue_date": "string or null",
    "place_of_issue": "string or null"
  }
}
"""

VISION_LAYOUT_PROMPT = """You are a document layout and classification AI. Analyze this page image.

CRITICAL CV vs STANDALONE DOCUMENT RULE:
- If this page is clearly part of a CV/resume (sections like Education/Experience/Skills/Languages, bullet lists, job history, profile summary), choose category "cv_resume".
- Do NOT label CV pages as "educational_documents" or "experience_certificates" based on section headings.
- Only use "educational_documents" for official standalone academic credentials (degree/transcript/marksheet) with institutional formatting, stamps/seals, signatures, roll/registration numbers, or course/grade tables.
- Only use "experience_certificates" for official employer letters/certificates with letterhead and stamp/signature.

1. LAYOUT: Is this page a SINGLE document (whole page) or MULTIPLE distinct documents (e.g. passport top, medical bottom)?
   - "single": one document fills the page
   - "multi": 2+ clearly separate documents in bands/sections (top-half, bottom-half, etc.)

2. If "single": give category, confidence, extracted_identity (same as standard classification).

3. If "multi": list regions from top to bottom. Each region: top_pct (0=top of page), height_pct (fraction of page height), and optional doc_type hint.
   Example: passport on top 50%%, medical on bottom 50%% -> regions: [{"top_pct": 0, "height_pct": 0.5, "doc_type": "passport"}, {"top_pct": 0.5, "height_pct": 0.5, "doc_type": "medical_reports"}]
   Use non-overlapping, adjacent bands. Min height_pct 0.08 per region.

4. Categories (BE SPECIFIC):
   - educational_documents: University degrees, diplomas, transcripts, academic certificates
   - experience_certificates: Employment certificates, experience letters, service certificates
   - navttc_reports: NAVTTC vocational training, government technical training
   - police_character_certificate: Police clearance, character certificates
   - certificates: Professional/IT certifications ONLY (CCNA, AWS, PMP, etc.)
   - cv_resume, passport, cnic, driving_license, contracts, medical_reports, photos, other_documents

5. Identity: name, father_name, cnic, passport_no, email, phone, date_of_birth, document_number, nationality, passport_expiry, expiry_date, issue_date, place_of_issue.

Return ONLY valid JSON:
{
  "layout": "single" | "multi",
  "category": "category_name",
  "confidence": 0.95,
  "extracted_identity": { ... },
  "regions": [{"top_pct": 0, "height_pct": 0.5, "doc_type": "passport"}, ...]
}
Omit "regions" when layout is "single". When "multi", "category" and "extracted_identity" apply to the primary/first region; we will re-classify each crop.
"""

# ------------------------------------------------------------------
# Two-pass triage: fast low-detail classify-only prompt (Pass 1)
# ------------------------------------------------------------------
VISION_TRIAGE_PROMPT = """Classify this document. Choose ONE category from this exact list:
cv_resume, passport, cnic, driving_license, educational_documents, experience_certificates,
navttc_reports, certificates, police_character_certificate, contracts, medical_reports, photos, other_documents

CRITICAL RULES:
- cv_resume: Has sections like Education / Experience / Skills / Languages / Profile Summary
- educational_documents: Official standalone academic credential (degree/transcript) with stamps, seals, institution header
- experience_certificates: Official employer letter with letterhead and stamp/signature
- cnic: Pakistani National ID Card (shows CNIC number xxxxx-xxxxxxx-x)
- passport: Passport copy or scan

Return ONLY valid JSON (no extra text):
{"category": "category_name", "confidence": 0.95}
"""

# Document types that NEED a high-detail second pass to extract identity fields.
# All other types return empty identity from the cheap Pass 1.
IDENTITY_EXTRACT_DOCS = {
    "passport",
    "cnic",
    "driving_license",
    "cv_resume",                    # need name/email/phone
    "police_character_certificate", # need name
    "medical_reports",              # need name
}

_PLACEHOLDER_VALUES = {"", "missing", "null", "undefined", "n/a", "na", "none", "not provided"}
_DATE_RE = r"(?:\d{2}[/-]\d{2}[/-]\d{2,4}|\d{4}[/-]\d{2}[/-]\d{2})"
_CNIC_RE_STR = r"\b\d{5}\s*[-–—]?\s*\d{7}\s*[-–—]?\s*\d\b|\b\d{13}\b"
_PASSPORT_RE_STR = r"\b[A-Z]{1,2}\s*\d{7,9}\b"
_PHONE_RE_STR = r"(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?)?\d{3,4}[\s-]?\d{4,7}"
_PAKISTANI_PASSPORT_TITLE_RE = re.compile(
    r"(?:islamic\s+republic\s+of\s+pakistan.*passport|passport.*islamic\s+republic\s+of\s+pakistan|\bcountry\s*code\b\s*[:#-]?\s*pak\b|\btype\b\s*[:#-]?\s*p\b)",
    re.I | re.S,
)
_PAKISTANI_PASSPORT_NO_RE = re.compile(r"\b[A-Z]{2}\s*\d{7}\b", re.I)
_PAKISTANI_CNIC_LAYOUT_RE = re.compile(
    r"(?:computeri[sz]ed\s+national\s+identity\s+card|national\s+identity\s+card|\bcnic\b|identity\s*number|nicop|smart\s+card)",
    re.I,
)
_PAKISTANI_POLICE_CERT_LAYOUT_RE = re.compile(
    r"(?:police\s+character\s+certificate|police\s+clearance\s+certificate|certificate\s+of\s+character|character\s+and\s+antecedents|district\s+police\s+officer|superintendent\s+of\s+police|no\s+criminal\s+record|for\s+immigration\s+purpose|for\s+travel(?:ling)?\s+abroad)",
    re.I,
)


def _clean_text(value: Any) -> str | None:
    text = str(value or "").strip()
    if not text or text.lower() in _PLACEHOLDER_VALUES:
        return None
    return text


async def _google_vision_ocr_image_bytes(image_bytes: bytes) -> str:
    if not GOOGLE_VISION_ENABLED:
        return ""

    try:
        import httpx

        payload = {
            "requests": [{
                "image": {"content": base64.b64encode(image_bytes).decode("utf-8")},
                "features": [{"type": "DOCUMENT_TEXT_DETECTION"}],
            }]
        }

        if GOOGLE_APPLICATION_CREDENTIALS_JSON:
            import google.auth.transport.requests as ga_requests
            import google.oauth2.service_account as sa

            creds = sa.Credentials.from_service_account_info(
                json.loads(GOOGLE_APPLICATION_CREDENTIALS_JSON),
                scopes=["https://www.googleapis.com/auth/cloud-vision"],
            )
            creds.refresh(ga_requests.Request())
            url = "https://vision.googleapis.com/v1/images:annotate"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {creds.token}",
            }
        else:
            url = f"https://vision.googleapis.com/v1/images:annotate?key={GOOGLE_VISION_API_KEY}"
            headers = {"Content-Type": "application/json"}

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, content=json.dumps(payload), headers=headers)

        if resp.status_code != 200:
            logger.warning(f"[Split] Google Vision HTTP {resp.status_code}: {resp.text[:200]}")
            return ""

        data = resp.json()
        return (data.get("responses", [{}])[0].get("fullTextAnnotation", {}).get("text", "") or "").strip()
    except Exception as e:
        logger.warning(f"[Split] Google Vision OCR failed: {e}")
        return ""


def _extract_labeled_value(text: str, labels: list[str], pattern: str) -> str | None:
    for label in labels:
        match = re.search(rf"(?im)\b{label}\b\s*[:#-]?\s*({pattern})", text)
        if match:
            return _clean_text(match.group(1))
    return None


def _extract_first_regex(text: str, patterns: list[re.Pattern[str] | str]) -> str | None:
    for pattern in patterns:
        match = re.search(pattern, text, re.I | re.M) if isinstance(pattern, str) else pattern.search(text)
        if match:
            return _clean_text(match.group(1) if match.lastindex else match.group(0))
    return None


def _normalize_name(value: str | None) -> str | None:
    text = _clean_text(value)
    if not text:
        return None
    text = re.sub(r"\s+", " ", text).strip(" -:")
    if len(text) < 3:
        return None
    lowered = text.lower()
    if any(tok in lowered for tok in ["passport", "cnic", "certificate", "license", "licence", "medical", "police", "curriculum vitae", "resume", "objective", "professional summary"]):
        return None
    return text


def _extract_name(text: str, doc_type: str) -> str | None:
    if doc_type == "passport":
        surname = _extract_labeled_value(text, [r"surname"], r"[^\n]{2,60}")
        given_names = _extract_labeled_value(text, [r"given\s+name(?:s)?", r"given\s+names"], r"[^\n]{2,60}")
        if surname or given_names:
            combined = " ".join(part for part in [given_names, surname] if part)
            candidate = _normalize_name(combined)
            if candidate:
                return candidate

    labeled = _extract_labeled_value(
        text,
        [r"full\s+name", r"name", r"applicant\s+name", r"holder\s+name"],
        r"[^\n]{3,80}",
    )
    if labeled:
        return _normalize_name(labeled)

    if doc_type == "cv_resume":
        for line in [ln.strip() for ln in text.splitlines()[:6] if ln.strip()]:
            if len(line.split()) >= 2 and len(line.split()) <= 5 and not re.search(r"\d", line):
                candidate = _normalize_name(line)
                if candidate:
                    return candidate
    return None


def _extract_identity_from_text(text: str, doc_type: str) -> dict[str, Any]:
    passport_no = None
    if doc_type == "passport":
        passport_no = _extract_labeled_value(
            text,
            [r"passport(?:\s*(?:no|number))?", r"document\s+no", r"passport\s*#", r"pp\s*no"],
            _PASSPORT_RE_STR,
        ) or _extract_first_regex(text, [_PAKISTANI_PASSPORT_NO_RE])

    cnic = None
    if doc_type == "cnic":
        cnic = _extract_labeled_value(
            text,
            [r"cnic", r"identity\s*number", r"national\s+identity\s+card", r"nic\s*no"],
            _CNIC_RE_STR,
        ) or _extract_first_regex(text, [_CNIC_RE_STR])

    identity: dict[str, Any] = {
        "name": _extract_name(text, doc_type),
        "father_name": _extract_labeled_value(text, [r"father'?s?\s+name", r"husband'?s?\s+name", r"s\/o", r"d\/o"], r"[^\n]{3,80}"),
        "cnic": cnic or _extract_labeled_value(text, [r"cnic", r"national\s+id(?:\s+card)?", r"id\s*card"], _CNIC_RE_STR) or _extract_first_regex(text, [_CNIC_RE_STR]),
        "passport_no": passport_no or _extract_labeled_value(text, [r"passport(?:\s*(?:no|number))?", r"pp\s*no", r"document\s+no"], _PASSPORT_RE_STR) or _extract_first_regex(text, [_PAKISTANI_PASSPORT_NO_RE, _PASSPORT_RE_STR]),
        "email": (re.search(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", text, re.I) or [None])[0],
        "phone": (re.search(_PHONE_RE_STR, text) or [None])[0],
        "date_of_birth": _extract_labeled_value(text, [r"date\s+of\s+birth", r"birth\s+date", r"d\.o\.b", r"dob"], _DATE_RE),
        "dob": None,
        "document_number": None,
        "nationality": _extract_labeled_value(text, [r"nationality", r"citizenship", r"country\s+of\s+origin"], r"[^\n]{2,40}"),
        "passport_expiry": _extract_labeled_value(text, [r"date\s+of\s+expiry", r"expiry\s+date", r"date\s+expiry"], _DATE_RE),
        "expiry_date": None,
        "issue_date": _extract_labeled_value(text, [r"date\s+of\s+issue", r"issue\s+date"], _DATE_RE),
        "place_of_issue": _extract_labeled_value(text, [r"place\s+of\s+issue", r"issued\s+at"], r"[^\n]{2,60}"),
    }

    if not identity["document_number"]:
        identity["document_number"] = identity["cnic"] or identity["passport_no"]
    if identity["date_of_birth"]:
        identity["dob"] = identity["date_of_birth"]
    if identity["passport_expiry"]:
        identity["expiry_date"] = identity["passport_expiry"]

    return _normalize_identity(identity)


# Many pages only MENTION a CNIC, passport or licence number: CVs, work letters, police
# certificates. That alone must never turn them into an ID paper, because the profile would
# then show "passport received" without a passport. The printed wording below is found on real
# ID papers only; a page that has it is left to the scores in _score_text_document.
_REAL_ID_PAPER_RE = re.compile(
    r"P\s?<\s?[A-Z]{3}|[A-Z0-9]<{2,}[A-Z0-9<]{4,}|<{6,}"
    r"|(?i:islamic\s+republic\s+of\s+pakistan\s+passport|previous\s+passport|tracking\s+number|booklet\s+number"
    r"|all\s+countries\s+of\s+the\s+world|pass\s+freely\s+without|immigration\s+(?:&|and)\s+passports"
    r"|registrar\s+general|country\s+of\s+stay|holder'?s?\s+signature|pakistan\s+national\s+identity\s+card)"
)
_LICENSE_CARD_RE = re.compile(r"licen[sc]ing\s+authority|this\s+licen[sc]e\s+is\s+property", re.I)
_LETTER_OR_CERTIFICATE_RE = re.compile(
    r"to\s+whom(?:\s*so)?(?:\s*ever)?\s+it\s+may\s+concern|\bcertif(?:y|ies|ied)\s+that\b"
    r"|police\s+(?:character|clearance|record)\s+certificate|certificate\s+of\s+(?:completion|registration|enrolment|supervision|experience)"
    r"|domicile\s+certificate|certificate\s+of\s+domicile|(?:service|immuni[sz]ation|vaccination)\s+certificate"
    r"|\bwafid\b|medical\s+cent(?:er|re)\s+name|pleased\s+to\s+offer\s+you|test\s+report\s+form|verification\s+report",
    re.I,
)
_CV_TITLE_RE = re.compile(r"curriculum\s+vita|\bbio[\s-]?data\b|\br[eé]sum[eé]\b(?!\s+(?:work|duty))|\beuropass\b", re.I)
_CV_PAGE_SIGNS = tuple(re.compile(p, re.I) for p in (
    r"\bobjectives?\b",
    r"\bexperiences?\b",
    r"\bskills?\b",
    r"\beducation(?:al)?\b|\bacademic\b|\bqualifications?\b",
    r"\breferences?\b",
    r"\bsummary\b|\babout\s+me\b|\bprofile\b",
    r"\b(?:employment|work|job|career)\s+history\b|\bemployment\s+record\b",
    r"\blanguages?\b",
    r"\bpersonal\s+(?:information|info|details?|data|profile)\b",
    r"\bresponsibilit(?:y|ies)\b|\bduties\b|\bachievements?\b",
    r"\bhobb(?:y|ies)\b|\binterests\b",
    r"\bmarital\s+status\b",
    r"[a-z0-9._%+-]+@[a-z0-9-]+\.[a-z]|\be-?mail\b",
    r"\((?:mobile|home|work)\)",  # the contact line of a Europass CV
    r"\bwhatsapp\b|\blinkedin\b",
))
_CV_MIN_TEXT = 250
_CV_MIN_SIGNS = 3


def _looks_like_cv_page(text: str) -> bool:
    """True for a page with clear CV headings that is neither a real ID paper nor a letter or certificate."""
    if len(text.strip()) < _CV_MIN_TEXT or _REAL_ID_PAPER_RE.search(text) or _LICENSE_CARD_RE.search(text):
        return False
    signs = sum(1 for sign in _CV_PAGE_SIGNS if sign.search(text))
    signs += 2 if _CV_TITLE_RE.search(text) else 0
    if _LETTER_OR_CERTIFICATE_RE.search(text) and signs < 2 * _CV_MIN_SIGNS:
        return False
    return signs >= _CV_MIN_SIGNS


def _classify_text_document(text: str) -> tuple[str, float]:
    text = text or ""
    category, confidence = _score_text_document(text)
    if category in {"passport", "cnic", "driving_license", "police_character_certificate", "medical_reports"} and _looks_like_cv_page(text):
        return "cv_resume", 0.95
    if category in {"passport", "cnic"} and not _REAL_ID_PAPER_RE.search(text) and (
        _LETTER_OR_CERTIFICATE_RE.search(text) or _LICENSE_CARD_RE.search(text)
    ):
        return _score_text_document(text, check_passport_and_cnic=False)
    return category, confidence


def _score_text_document(text: str, check_passport_and_cnic: bool = True) -> tuple[str, float]:
    lower = (text or "").lower()
    if not lower.strip():
        return "other_documents", 0.0

    has_mrz = bool(re.search(r"[A-Z0-9<]{20,}", text))
    has_cnic = bool(re.search(_CNIC_RE_STR, text))
    has_passport_no = bool(_PAKISTANI_PASSPORT_NO_RE.search(text) or re.search(_PASSPORT_RE_STR, text))
    has_pakistani_passport_layout = bool(_PAKISTANI_PASSPORT_TITLE_RE.search(text))
    has_pakistani_cnic_layout = bool(_PAKISTANI_CNIC_LAYOUT_RE.search(text))
    has_pakistani_police_layout = bool(_PAKISTANI_POLICE_CERT_LAYOUT_RE.search(text))

    passport_score = 0
    passport_score += 3 if "passport" in lower else 0
    passport_score += 4 if has_pakistani_passport_layout else 0
    passport_score += 2 if has_mrz else 0
    passport_score += 1 if has_passport_no else 0
    passport_score += sum(1 for kw in ["place of issue", "date of issue", "date of expiry", "nationality", "country code", "surname", "given name"] if kw in lower)

    cnic_score = 0
    cnic_score += 3 if "cnic" in lower else 0
    cnic_score += 4 if has_pakistani_cnic_layout else 0
    cnic_score += 2 if "national identity card" in lower else 0
    cnic_score += 2 if has_cnic else 0
    cnic_score += sum(1 for kw in ["father name", "husband name", "identity number", "id card", "gender", "country of stay"] if kw in lower)
    cnic_score += 3 if "registrar general of pakistan" in lower else 0
    cnic_score += 2 if has_cnic and any(kw in lower for kw in ["father name", "identity number", "country of stay", "date of birth"]) else 0

    driving_score = 0
    driving_score += 3 if "driving license" in lower or "driving licence" in lower else 0
    driving_score += 2 if "license no" in lower or "licence no" in lower else 0
    driving_score += sum(1 for kw in ["vehicle", "authority", "validity", "dl no"] if kw in lower)

    police_score = 0
    police_score += 3 if "police character" in lower else 0
    police_score += 4 if has_pakistani_police_layout else 0
    police_score += 3 if "police clearance" in lower or "clearance certificate" in lower else 0
    police_score += sum(1 for kw in ["criminal record", "superintendent of police", "district police officer", "character certificate", "for immigration", "for traveling abroad"] if kw in lower)

    medical_score = 0
    medical_score += 3 if "medical certificate" in lower or "medical report" in lower else 0
    medical_score += sum(1 for kw in ["hospital", "clinic", "diagnosis", "fit for", "laboratory", "x-ray", "blood group"] if kw in lower)

    cv_score = 0
    cv_score += 4 if "curriculum vitae" in lower or "resume" in lower else 0
    cv_score += sum(1 for kw in [
        "objective",
        "experience",
        "skills",
        "skill",
        "education",
        "references",
        "professional summary",
        "employment history",
        "contact info",
        "profile",
    ] if kw in lower)

    educational_score = 0
    educational_score += sum(2 for kw in ["transcript", "marksheet", "semester", "cgpa", "gpa", "board of", "roll no", "registration no"] if kw in lower)
    educational_score += sum(1 for kw in ["degree", "diploma", "bachelor", "master", "intermediate", "matric", "university", "college", "school"] if kw in lower)

    certificate_score = 0
    certificate_score += 2 if "certificate" in lower else 0
    certificate_score += sum(1 for kw in ["training", "completion", "attendance", "course", "workshop", "seminar", "navttc", "experience certificate", "service certificate"] if kw in lower)

    if check_passport_and_cnic and cnic_score >= 4 and (cnic_score >= passport_score or (has_cnic and not has_mrz and not has_passport_no)):
        return "cnic", 0.98
    if check_passport_and_cnic and passport_score >= 4:
        return "passport", 0.97
    if driving_score >= 4:
        return "driving_license", 0.95
    if police_score >= 4:
        return "police_character_certificate", 0.95
    if medical_score >= 4:
        return "medical_reports", 0.93
    if cv_score >= 4:
        return "cv_resume", 0.93
    if educational_score >= 5 and cv_score < 3:
        return "educational_documents", 0.91
    if "navttc" in lower:
        return "navttc_reports", 0.9
    if certificate_score >= 3 and cv_score < 3:
        if "experience certificate" in lower or "service certificate" in lower or "employment certificate" in lower:
            return "experience_certificates", 0.9
        return "certificates", 0.9
    return "other_documents", 0.45


async def _classify_page_with_google_ocr(image_base64: str) -> dict[str, Any]:
    image_bytes = base64.b64decode(image_base64)
    text = await _google_vision_ocr_image_bytes(image_bytes)
    category, confidence = _classify_text_document(text)
    identity = _extract_identity_from_text(text, category) if category in IDENTITY_EXTRACT_DOCS else _normalize_identity({})
    return {
        "layout": "single",
        "regions": [],
        "category": category,
        "confidence": confidence,
        "extracted_identity": identity,
        "raw_text": text,
    }


def _normalize_identity(raw: dict) -> dict:
    out = {k: raw.get(k) for k in (
        "name", "father_name", "cnic", "passport_no", "email", "phone",
        "date_of_birth", "dob", "document_number", "nationality",
        "passport_expiry", "expiry_date", "issue_date", "place_of_issue",
    )}
    if out.get("expiry_date") and not out.get("passport_expiry"):
        out["passport_expiry"] = out["expiry_date"]
    if out.get("dob") and not out.get("date_of_birth"):
        out["date_of_birth"] = out["dob"]
    if out.get("date_of_birth") and not out.get("dob"):
        out["dob"] = out["date_of_birth"]
    
    # CRITICAL: Validate nationality based on document indicators
    # Pakistani CNIC or Pakistani Passport MUST have nationality = "Pakistani"
    cnic_value = out.get("cnic") or ""
    passport_value = out.get("passport_no") or ""
    place_of_issue = out.get("place_of_issue") or ""
    
    # Check if this is a Pakistani document
    is_pakistani_doc = False
    
    # Check CNIC format (Pakistani CNIC format: 12345-1234567-1 or 13 digits)
    if cnic_value:
        cnic_clean = cnic_value.replace("-", "").replace(" ", "")
        if len(cnic_clean) == 13 and cnic_clean.isdigit():
            is_pakistani_doc = True
    
    # Check passport number (Pakistani passports usually start with PA, AB, or similar)
    if passport_value:
        passport_upper = passport_value.upper().strip()
        if passport_upper.startswith("PA") or passport_upper.startswith("AB"):
            is_pakistani_doc = True
    
    # Check place of issue (Pakistani cities)
    pakistani_cities = ["islamabad", "karachi", "lahore", "peshawar", "quetta", "multan", "faisalabad", "rawalpindi"]
    if place_of_issue.lower() in pakistani_cities:
        is_pakistani_doc = True
    
    # If it's a Pakistani document, enforce nationality
    if is_pakistani_doc:
        if out.get("nationality") and out.get("nationality").lower() != "pakistani":
            logger.warning(f"Overriding nationality from '{out.get('nationality')}' to 'Pakistani' based on document indicators (CNIC/Passport)")
        out["nationality"] = "Pakistani"
    
    return out


def pdf_to_page_images(pdf_bytes: bytes) -> list[tuple[int, bytes]]:
    """Convert PDF to list of (page_idx, jpeg_bytes)."""
    import fitz
    from PIL import Image

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    result = []
    for i in range(len(doc)):
        page = doc[i]
        # Render scanned pages at a higher resolution and keep them lossless for OCR.
        pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        result.append((i, buf.getvalue()))
    doc.close()
    return result


def _looks_like_photo_only_pdf_page(pdf_bytes: bytes, page_idx: int, raw_text: str) -> bool:
    text = (raw_text or "").strip()
    if text:
        return False

    try:
        candidates = extract_embedded_image_candidates_from_pdf_page(pdf_bytes, page_idx)
    except Exception:
        return False

    if len(candidates) != 1:
        return False

    candidate = candidates[0]
    if candidate.width < 500 or candidate.height < 500:
        return False

    aspect_ratio = candidate.width / max(1, candidate.height)
    return 0.75 <= aspect_ratio <= 0.95


def image_to_page_images(img_bytes: bytes) -> list[tuple[int, bytes]]:
    """Single image -> one 'page'."""
    return [(0, img_bytes)]


def _parse_vision_json(text: str) -> dict[str, Any]:
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return json.loads(text.strip())


# ------------------------------------------------------------------
# Smart segment-skip helpers — feature extraction + reclassify gate
# ------------------------------------------------------------------

# Keywords whose sudden appearance strongly signals a document-type boundary
_IDENTITY_KW = {"passport", "nationality", "mrz", "cnic", "driving", "driver"}
_CERT_KW     = {"certificate", "degree", "university", "awarded", "transcript", "diploma"}
_CV_KW       = {"experience", "education", "skills", "objective", "summary", "profile"}

# Regex patterns that FORCE a full reclassification regardless of similarity
_MRZ_RE   = re.compile(r"[A-Z0-9<]{30,}")
_CNIC_RE  = re.compile(r"\d{5}-\d{7}-\d")


def _extract_page_text_features(pdf_bytes: bytes, page_idx: int) -> dict:
    """
    Use PyMuPDF to extract cheap text-level features from a single PDF page.
    Returns a dict used by _should_reclassify to decide whether to skip Vision.
    """
    try:
        import fitz
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        page = doc[page_idx]
        text = page.get_text() or ""
        blocks = page.get_text("blocks") or []
        doc.close()

        text_lower = text.lower()
        words = set(text_lower.split())
        return {
            "text_length": len(text),
            "block_count": len(blocks),
            "has_cv_kw":       bool(_CV_KW & words),
            "has_identity_kw": bool(_IDENTITY_KW & words),
            "has_cert_kw":     bool(_CERT_KW & words),
            "has_mrz":         bool(_MRZ_RE.search(text)),
            "has_cnic":        bool(_CNIC_RE.search(text)),
        }
    except Exception:
        return {}


def _should_reclassify(
    prev: dict, curr: dict, prev_category: str, prev_confidence: float
) -> bool:
    """
    Return True if the current page should be fully reclassified (new Vision call).
    Return False if it can safely inherit the previous page's classification.
    Safe-side: when in doubt, reclassify.
    """
    if not prev or not curr:
        return True  # no features to compare → always classify

    # Low previous confidence → always reclassify
    if prev_confidence < 0.85:
        return True

    # Forced re-classify: MRZ or CNIC pattern found on current page
    if curr.get("has_mrz") or curr.get("has_cnic"):
        return True

    # Text-length ratio: a sudden drop/spike signals a new document
    prev_len = max(1, prev.get("text_length", 1))
    curr_len = curr.get("text_length", 0)
    ratio = curr_len / prev_len
    if ratio < 0.35 or ratio > 2.8:
        return True

    # Block-count ratio: CV has many text blocks; passport has very few
    prev_blk = max(1, prev.get("block_count", 1))
    curr_blk = curr.get("block_count", 0)
    blk_ratio = curr_blk / prev_blk
    if blk_ratio < 0.4 or blk_ratio > 2.5:
        return True

    # Keyword-domain shift: new keyword class appearing on current page
    if prev_category == "cv_resume":
        # CV → identity doc or standalone certificate
        if curr.get("has_identity_kw") or curr.get("has_cert_kw"):
            return True
    elif prev_category in {"passport", "cnic", "driving_license"}:
        # Identity doc → CV-like page
        if curr.get("has_cv_kw"):
            return True
    elif prev_category in {
        "educational_documents", "experience_certificates",
        "navttc_reports", "certificates", "police_character_certificate",
        "medical_reports", "contracts",
    }:
        # Certificate-type → identity doc or CV
        if curr.get("has_identity_kw") or curr.get("has_cv_kw"):
            return True

    return False


async def classify_page_vision(image_base64: str, openai_api_key: str) -> dict[str, Any]:
    del openai_api_key
    return await _classify_page_with_google_ocr(image_base64)


async def classify_page_vision_with_layout(image_base64: str, openai_api_key: str) -> dict[str, Any]:
    del openai_api_key
    return await _classify_page_with_google_ocr(image_base64)


def extract_pages_as_pdf_bytes(pdf_bytes: bytes, page_indices: list[int]) -> bytes:
    """Extract given pages from PDF into a new PDF (bytes)."""
    import fitz

    src = fitz.open(stream=pdf_bytes, filetype="pdf")
    dst = fitz.open()
    for i in page_indices:
        dst.insert_pdf(src, from_page=i, to_page=i)
    buf = io.BytesIO()
    dst.save(buf, deflate=True)
    out = buf.getvalue()
    src.close()
    dst.close()
    return out


def image_bytes_to_pdf(img_bytes: bytes) -> bytes:
    """Build 1-page PDF from image bytes (PNG/JPEG)."""
    import fitz
    from PIL import Image

    doc = fitz.open()
    pil = Image.open(io.BytesIO(img_bytes))
    w, h = pil.size
    page = doc.new_page(width=w, height=h)
    img_bio = io.BytesIO()
    pil.save(img_bio, format="PNG")
    # IMPORTANT: PyMuPDF expects raw bytes for `stream=...`, not a BytesIO object.
    # Passing BytesIO can lead to blank pages in some environments.
    page.insert_image(page.rect, stream=img_bio.getvalue())
    buf = io.BytesIO()
    doc.save(buf, deflate=True)
    out = buf.getvalue()
    doc.close()
    return out


def extract_photo_as_jpeg(img_bytes: bytes) -> bytes:
    """
    Convert image to high-quality JPEG for photo documents.
    This ensures photos are stored as actual images, not PDFs.
    Returns JPEG bytes suitable for direct storage and display.
    
    Version: 2.1.0 - Enhanced with embedded image extraction
    """
    from PIL import Image
    
    try:
        # Open and convert to RGB (handles PNG with transparency, etc.)
        pil = Image.open(io.BytesIO(img_bytes))
        
        # Log image info
        logger.info(f"[PhotoExtract] Converting image to JPEG: {pil.size[0]}x{pil.size[1]}px, mode={pil.mode}")
        
        # Handle different image modes
        if pil.mode == 'RGBA':
            # Create white background for transparency
            rgb_image = Image.new('RGB', pil.size, (255, 255, 255))
            rgb_image.paste(pil, mask=pil.split()[3])  # Use alpha channel as mask
            pil = rgb_image
        elif pil.mode != 'RGB':
            pil = pil.convert('RGB')
        
        # Save as high-quality JPEG
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=95, optimize=True)
        buf.seek(0)
        
        jpeg_bytes = buf.getvalue()
        logger.info(f"[PhotoExtract] ✅ Created JPEG: {len(jpeg_bytes)} bytes")
        
        return jpeg_bytes
    except Exception as e:
        logger.error(f"[PhotoExtract] ❌ Failed to convert image to JPEG: {e}")
        raise


def extract_photo_from_pdf_page(pdf_bytes: bytes, page_num: int = 0) -> bytes:
    """
    Extract photo from PDF page as JPEG.
    
    Strategy:
    1. Try to extract embedded images first (proper way for photos)
    2. If no images found, convert entire page to JPEG (fallback)
    3. Return the largest image if multiple found
    
    Version: 2.1.0 - Proper embedded image extraction
    Returns: JPEG bytes
    """
    import fitz
    from PIL import Image
    
    logger.info(f"[PhotoExtract] v2.1 - Extracting photo from PDF page {page_num}")
    
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        page = doc[page_num]
        
        # Try to extract embedded images first (PROPER WAY)
        image_list = page.get_images(full=True)
        logger.info(f"[PhotoExtract] Found {len(image_list)} embedded images on page")
        
        if image_list:
            # Extract all embedded images
            jpeg_images = []
            
            for img_index, img_info in enumerate(image_list):
                try:
                    xref = img_info[0]
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    image_ext = base_image["ext"]
                    
                    logger.info(f"[PhotoExtract] Image {img_index + 1}: {image_ext}, {len(image_bytes)} bytes")
                    
                    # Convert to JPEG if not already
                    if image_ext.lower() in ['jpg', 'jpeg']:
                        jpeg_bytes = image_bytes
                    else:
                        # Convert using PIL - pass the original image_bytes, not raw pixels!
                        jpeg_bytes = extract_photo_as_jpeg(image_bytes)
                    
                    jpeg_images.append(jpeg_bytes)
                    
                except Exception as e:
                    logger.warning(f"[PhotoExtract] Failed to extract image {img_index + 1}: {e}")
                    continue
            
            if jpeg_images:
                # Return largest image (likely the main photo)
                largest = max(jpeg_images, key=len)
                logger.info(f"[PhotoExtract] ✅ Extracted {len(jpeg_images)} image(s), using largest ({len(largest)} bytes)")
                doc.close()
                return largest
        
        # Fallback: Convert entire page to JPEG
        logger.warning(f"[PhotoExtract] No embedded images found, converting entire page to JPEG")
        
        mat = fitz.Matrix(2.0, 2.0)  # 2x scale for quality
        pix = page.get_pixmap(matrix=mat)
        
        logger.info(f"[PhotoExtract] Rendered page: {pix.width}x{pix.height}px")
        
        # Convert pixmap to JPEG via PIL
        img_data = pix.tobytes("ppm")
        pil_image = Image.open(io.BytesIO(img_data))
        
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        
        buf = io.BytesIO()
        pil_image.save(buf, format="JPEG", quality=95, optimize=True)
        jpeg_bytes = buf.getvalue()
        
        logger.info(f"[PhotoExtract] ✅ Converted page to JPEG: {len(jpeg_bytes)} bytes")
        
        doc.close()
        pix = None
        
        return jpeg_bytes
        
    except Exception as e:
        logger.error(f"[PhotoExtract] ❌ Failed to extract photo: {e}")
        raise


def apply_confidence_gate(category: str, confidence: float) -> tuple[str, float]:
    """If confidence < threshold, map to other_documents."""
    if confidence < CONFIDENCE_THRESHOLD:
        return "other_documents", confidence
    return category, confidence


def needs_review_from_confidence(confidence: float) -> bool:
    """True when confidence < threshold (ambiguous); no blocking."""
    return confidence < CONFIDENCE_THRESHOLD


def crop_image_by_band(img_bytes: bytes, top_pct: float, height_pct: float) -> bytes:
    """Crop image to vertical band [top_pct, top_pct + height_pct]. Returns PNG bytes."""
    from PIL import Image

    pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    w, h = pil.size
    y1 = max(0, int(top_pct * h))
    y2 = min(h, int((top_pct + height_pct) * h))
    cropped = pil.crop((0, y1, w, y2))
    buf = io.BytesIO()
    cropped.save(buf, format="PNG")
    return buf.getvalue()


MIN_BAND_HEIGHT = 0.08


def group_consecutive_pages(
    documents: list[dict[str, Any]],
    pdf_bytes: bytes | None,
    is_pdf: bool,
) -> list[dict[str, Any]]:
    """
    Phase 2 grouping: consecutive full-page units (split_strategy "page") with same doc_type
    -> one logical document. Rebuild one multi-page PDF per group; set split_strategy "grouped".
    Region units are never grouped; they stay as standalone 1-page docs.
    """
    out: list[dict[str, Any]] = []
    group: list[dict[str, Any]] = []

    def flush_group() -> None:
        if not group:
            return
        if len(group) == 1:
            out.append(group[0])
            return
        # Merge 2+ page-level docs from original PDF
        pages_ordered = sorted(set(p for d in group for p in d["pages"]))
        if not is_pdf or not pdf_bytes:
            # Single image or no PDF: cannot merge; emit each as-is (should not reach 2+ with single page)
            for d in group:
                out.append(d)
            return
        merged_pdf = extract_pages_as_pdf_bytes(pdf_bytes, pages_ordered)
        first = group[0]
        conf_min = min(d["confidence"] for d in group)
        any_review = any(d.get("needs_review", False) for d in group)
        out.append({
            "doc_type": first["doc_type"],
            "pages": pages_ordered,
            "regions": [],
            "confidence": conf_min,
            "identity": first.get("identity") or {},
            "pdf_base64": base64.b64encode(merged_pdf).decode("utf-8"),
            "split_strategy": "grouped",
            "needs_review": any_review,
        })

    for doc in documents:
        strategy = doc.get("split_strategy") or "page"
        if strategy == "region":
            flush_group()
            group = []
            out.append(doc)
            continue
        # strategy == "page"
        pages = doc.get("pages") or []
        page_idx = pages[0] if pages else -1
        dtype = doc.get("doc_type") or "other_documents"
        if not group:
            group.append(doc)
            continue
        last_page = max(p for d in group for p in d["pages"]) if group else -2
        same_type = (group[0].get("doc_type") or "other_documents") == dtype
        consecutive = page_idx == last_page + 1
        if same_type and consecutive:
            group.append(doc)
        else:
            flush_group()
            group = [doc]

    flush_group()
    return out


def _append_doc(
    documents: list[dict],
    doc_type: str,
    confidence: float,
    identity: dict,
    pdf_bytes: bytes,
    page_idx: int,
    regions: list,
    split_strategy: str,
    image_bytes: bytes | None = None,  # Optional: raw image bytes for photos
) -> None:
    """
    Append a document to the results list.
    For 'photos' category, saves as JPEG instead of PDF for proper display.
    """
    nr = needs_review_from_confidence(confidence)
    
    # PRODUCTION FIX v2.1: Store photos as JPEG images, not PDFs
    # Extract embedded images from PDF properly
    if doc_type == "photos" and pdf_bytes:
        try:
            # Extract photo from PDF page (proper embedded image extraction)
            logger.info(f"[AppendDoc] Photo document detected (page {page_idx}), extracting as JPEG...")
            jpeg_bytes = extract_photo_from_pdf_page(pdf_bytes, 0)  # Extract from first page of this PDF chunk
            logger.info(f"[AppendDoc] ✅ Photo extracted successfully: {len(jpeg_bytes)} bytes JPEG")
            
            documents.append({
                "doc_type": doc_type,
                "pages": [page_idx],
                "regions": regions,
                "confidence": confidence,
                "identity": identity,
                "pdf_base64": base64.b64encode(jpeg_bytes).decode("utf-8"),
                "split_strategy": split_strategy,
                "needs_review": nr,
                "is_image": True,  # Flag to indicate this is an image, not a PDF
                "mime_type": "image/jpeg",
            })
        except Exception as e:
            logger.error(f"[AppendDoc] ❌ Failed to extract photo as JPEG: {e}, falling back to PDF")
            # Fallback to PDF if JPEG extraction fails
            documents.append({
                "doc_type": doc_type,
                "pages": [page_idx],
                "regions": regions,
                "confidence": confidence,
                "identity": identity,
                "pdf_base64": base64.b64encode(pdf_bytes).decode("utf-8"),
                "split_strategy": split_strategy,
                "needs_review": nr,
                "is_image": False,
                "mime_type": "application/pdf",
            })
    else:
        # Standard PDF handling for all other document types
        documents.append({
            "doc_type": doc_type,
            "pages": [page_idx],
            "regions": regions,
            "confidence": confidence,
            "identity": identity,
            "pdf_base64": base64.b64encode(pdf_bytes).decode("utf-8"),
            "split_strategy": split_strategy,
            "needs_review": nr,
            "is_image": False,
            "mime_type": "application/pdf",
        })


async def _process_page_textract_vision(
    page_idx: int,
    img_bytes: bytes,
    pdf_bytes: bytes | None,
    is_pdf: bool,
    aws_region: str,
    openai_api_key: str,
    documents: list[dict],
) -> None:
    """Engine A: Textract layout -> regions; Vision classify. Per-page fallback to Vision on Textract error."""
    from PIL import Image

    pil = Image.open(io.BytesIO(img_bytes))
    w, h = pil.size
    regions: list[dict] = []
    use_tx = False

    if get_blocks_from_image and cluster_blocks_to_regions and validate_no_overlap and crop_image_to_region:
        try:
            blocks = get_blocks_from_image(img_bytes, region=aws_region)
            regions = cluster_blocks_to_regions(blocks, w, h)
            if len(regions) > 1 and validate_no_overlap(regions):
                use_tx = True
            else:
                regions = [{"left": 0, "top": 0, "width": 1.0, "height": 1.0}]
        except Exception as e:
            logger.warning(f"[Split] Textract failed page {page_idx}: {e}, using Vision-only for this page")
            regions = [{"left": 0, "top": 0, "width": 1.0, "height": 1.0}]

    if not use_tx or len(regions) <= 1:
        b64 = base64.b64encode(img_bytes).decode("utf-8")
        try:
            v = await classify_page_vision(b64, openai_api_key)
        except Exception as e:
            logger.warning(f"[Split] Vision failed page {page_idx}: {e}")
            v = {"category": "other_documents", "confidence": 0.0, "extracted_identity": {}}
        cat = v.get("category") or "other_documents"
        conf = float(v.get("confidence") or 0.0)
        cat, conf = apply_confidence_gate(cat, conf)
        # Normalize category to canonical doc_type
        doc_type = normalize_doc_type(cat)
        identity = v.get("extracted_identity") or {}
        
        # CRITICAL: Enforce nationality for Pakistani documents
        if doc_type in ['cnic', 'passport']:
            # If document is CNIC or Passport, enforce Pakistani nationality
            if identity.get("nationality") and identity.get("nationality").lower() != "pakistani":
                logger.warning(f"Overriding nationality from '{identity.get('nationality')}' to 'Pakistani' for {doc_type} document")
            identity["nationality"] = "Pakistani"
        
        pdf_one = extract_pages_as_pdf_bytes(pdf_bytes, [page_idx]) if is_pdf and pdf_bytes else image_bytes_to_pdf(img_bytes)
        _append_doc(documents, doc_type, conf, identity, pdf_one, page_idx, [], "page", image_bytes=img_bytes)
        return

    for ri, reg in enumerate(regions):
        try:
            cropped = crop_image_to_region(img_bytes, reg)
        except Exception as e:
            logger.warning(f"[Split] Crop failed page {page_idx} region {ri}: {e}")
            continue
        b64 = base64.b64encode(cropped).decode("utf-8")
        try:
            v = await classify_page_vision(b64, openai_api_key)
        except Exception as e:
            logger.warning(f"[Split] Vision failed page {page_idx} region {ri}: {e}")
            v = {"category": "other_documents", "confidence": 0.0, "extracted_identity": {}}
        cat = v.get("category") or "other_documents"
        conf = float(v.get("confidence") or 0.0)
        cat, conf = apply_confidence_gate(cat, conf)
        # Normalize category to canonical doc_type
        doc_type = normalize_doc_type(cat)
        identity = v.get("extracted_identity") or {}
        
        # CRITICAL: Enforce nationality for Pakistani documents
        if doc_type in ['cnic', 'passport']:
            # If document is CNIC or Passport, enforce Pakistani nationality
            if identity.get("nationality") and identity.get("nationality").lower() != "pakistani":
                logger.warning(f"Overriding nationality from '{identity.get('nationality')}' to 'Pakistani' for {doc_type} document (region)")
            identity["nationality"] = "Pakistani"
        
        pdf_one = image_bytes_to_pdf(cropped)
        _append_doc(documents, doc_type, conf, identity, pdf_one, page_idx, [reg], "region", image_bytes=cropped)


async def _process_page_vision_only(
    page_idx: int,
    img_bytes: bytes,
    pdf_bytes: bytes | None,
    is_pdf: bool,
    openai_api_key: str,
    documents: list[dict],
) -> None:
    """Engine B: Vision layout + classification; optional multi-region bands + 2nd Vision per crop."""
    b64 = base64.b64encode(img_bytes).decode("utf-8")
    try:
        v = await classify_page_vision_with_layout(b64, openai_api_key)
    except Exception as e:
        logger.warning(f"[Split] Vision layout failed page {page_idx}: {e}")
        v = {"layout": "single", "category": "other_documents", "confidence": 0.0, "extracted_identity": {}, "regions": []}

    layout = (v.get("layout") or "single").lower()
    raw_regions = v.get("regions") or []
    cat = v.get("category") or "other_documents"
    conf = float(v.get("confidence") or 0.0)
    identity = v.get("extracted_identity") or {}
    raw_text = v.get("raw_text") or ""

    if is_pdf and pdf_bytes and _looks_like_photo_only_pdf_page(pdf_bytes, page_idx, raw_text):
        pdf_one = extract_pages_as_pdf_bytes(pdf_bytes, [page_idx])
        _append_doc(documents, "photos", 0.95, _normalize_identity({}), pdf_one, page_idx, [], "page", image_bytes=img_bytes)
        return

    if layout != "multi" or len(raw_regions) < 2:
        cat, conf = apply_confidence_gate(cat, conf)
        # Normalize category to canonical doc_type
        doc_type = normalize_doc_type(cat)
        
        # CRITICAL: Enforce nationality for Pakistani documents
        if doc_type in ['cnic', 'passport']:
            # If document is CNIC or Passport, enforce Pakistani nationality
            if identity.get("nationality") and identity.get("nationality").lower() != "pakistani":
                logger.warning(f"Overriding nationality from '{identity.get('nationality')}' to 'Pakistani' for {doc_type} document (vision-only single)")
            identity["nationality"] = "Pakistani"
        
        pdf_one = extract_pages_as_pdf_bytes(pdf_bytes, [page_idx]) if is_pdf and pdf_bytes else image_bytes_to_pdf(img_bytes)
        _append_doc(documents, doc_type, conf, identity, pdf_one, page_idx, [], "page", image_bytes=img_bytes)
        return

    # Multi-region: validate bands (min height, non-overlapping), crop each, optional 2nd Vision pass
    bands = []
    for r in raw_regions:
        top = float(r.get("top_pct") or 0)
        height = float(r.get("height_pct") or 0)
        if height < MIN_BAND_HEIGHT:
            continue
        bands.append({"top_pct": top, "height_pct": height, "doc_type_hint": r.get("doc_type")})

    if not bands:
        cat, conf = apply_confidence_gate(cat, conf)
        # Normalize category to canonical doc_type
        doc_type = normalize_doc_type(cat)
        
        # CRITICAL: Enforce nationality for Pakistani documents
        if doc_type in ['cnic', 'passport']:
            # If document is CNIC or Passport, enforce Pakistani nationality
            if identity.get("nationality") and identity.get("nationality").lower() != "pakistani":
                logger.warning(f"Overriding nationality from '{identity.get('nationality')}' to 'Pakistani' for {doc_type} document (vision-only fallback)")
            identity["nationality"] = "Pakistani"
        
        pdf_one = extract_pages_as_pdf_bytes(pdf_bytes, [page_idx]) if is_pdf and pdf_bytes else image_bytes_to_pdf(img_bytes)
        _append_doc(documents, doc_type, conf, identity, pdf_one, page_idx, [], "page", image_bytes=img_bytes)
        return

    for band in bands:
        try:
            cropped = crop_image_by_band(img_bytes, band["top_pct"], band["height_pct"])
        except Exception as e:
            logger.warning(f"[Split] Band crop failed page {page_idx}: {e}")
            continue
        cb64 = base64.b64encode(cropped).decode("utf-8")
        try:
            v2 = await classify_page_vision(cb64, openai_api_key)
        except Exception as e:
            logger.warning(f"[Split] Vision per-region failed page {page_idx}: {e}")
            v2 = {"category": band.get("doc_type_hint") or "other_documents", "confidence": 0.0, "extracted_identity": {}}
        rc = v2.get("category") or band.get("doc_type_hint") or "other_documents"
        rconf = float(v2.get("confidence") or 0.0)
        rc, rconf = apply_confidence_gate(rc, rconf)
        # Normalize category to canonical doc_type
        rdoc_type = normalize_doc_type(rc)
        ridentity = v2.get("extracted_identity") or {}
        
        # CRITICAL: Enforce nationality for Pakistani documents
        if rdoc_type in ['cnic', 'passport']:
            # If document is CNIC or Passport, enforce Pakistani nationality
            if ridentity.get("nationality") and ridentity.get("nationality").lower() != "pakistani":
                logger.warning(f"Overriding nationality from '{ridentity.get('nationality')}' to 'Pakistani' for {rdoc_type} document (multi-region)")
            ridentity["nationality"] = "Pakistani"
        
        pdf_one = image_bytes_to_pdf(cropped)
        reg = {"left": 0, "top": band["top_pct"], "width": 1.0, "height": band["height_pct"]}
        _append_doc(documents, rdoc_type, rconf, ridentity, pdf_one, page_idx, [reg], "region", image_bytes=cropped)


async def run_split_and_categorize(
    file_content: bytes,
    file_name: str,
    is_pdf: bool,
    openai_api_key: str,
    candidate_data: Optional[dict] = None,
    use_textract: Optional[bool] = None,
    exhaustive_page_scan: bool = False,
) -> dict[str, Any]:
    """
    OCR-first split and categorize using Google Vision text extraction and deterministic rules.
    Returns { success, engine_used, documents[] } with doc_type, pages, split_strategy, confidence, identity, pdf_base64, needs_review.
    """
    if is_pdf:
        pages = pdf_to_page_images(file_content)
        pdf_bytes = file_content
    else:
        pages = image_to_page_images(file_content)
        pdf_bytes = None

    documents: list[dict[str, Any]] = []
    engine_used = "google_vision_ocr" if GOOGLE_VISION_ENABLED else "ocr_unavailable"

    # Smart-skip state: track previous page features, category and confidence.
    # Exhaustive mode disables this optimization so mixed scanned bundles are
    # always classified page-by-page before any grouping decisions are made.
    prev_features: dict = {}
    prev_category: str | None = None
    prev_confidence: float = 0.0

    for page_idx, img_bytes in pages:
        # ── Smart segment-skip check ───────────────────────────────────────
        # Only applies to PDFs (we need text features); never skips page 0;
        # never skips if prev confidence was low.
        if not exhaustive_page_scan and is_pdf and page_idx > 0 and prev_category is not None:
            curr_features = _extract_page_text_features(file_content, page_idx)
            should_reclassify = _should_reclassify(
                prev_features, curr_features, prev_category, prev_confidence
            )
            if not should_reclassify:
                # Inherit previous classification — zero Vision API calls for this page
                logger.info(
                    f"[Split] Page {page_idx}: text-similar to page {page_idx - 1} "
                    f"({prev_category}, conf={prev_confidence:.2f}) — inheriting, skipping Vision call"
                )
                pdf_one = (
                    extract_pages_as_pdf_bytes(file_content, [page_idx])
                    if is_pdf
                    else image_bytes_to_pdf(img_bytes)
                )
                _append_doc(
                    documents, prev_category, prev_confidence,
                    {},           # empty identity for inherited pages
                    pdf_one, page_idx, [], "page",
                    image_bytes=img_bytes,
                )
                prev_features = curr_features
                continue
            # Features differ → full classification below
            prev_features = curr_features
        elif not exhaustive_page_scan and is_pdf:
            prev_features = _extract_page_text_features(file_content, page_idx)
        await _process_page_vision_only(
            page_idx, img_bytes, pdf_bytes, is_pdf, openai_api_key, documents
        )

        # Update skip-state from the document just appended
        if documents:
            last_doc = documents[-1]
            prev_category = last_doc.get("doc_type") or prev_category
            prev_confidence = float(last_doc.get("confidence") or 0.0)

    # Heuristic: if the upload is mostly a passport, treat nearby low-confidence other_documents pages
    # as passport too (common when users scan blank passport pages).
    if not exhaustive_page_scan:
        try:
            page_docs = [d for d in documents if (d.get("split_strategy") or "page") == "page"]
            passport_docs = [d for d in page_docs if d.get("doc_type") == "passport"]
            if page_docs and passport_docs:
                passport_ratio = len(passport_docs) / max(1, len(page_docs))
                if passport_ratio >= 0.5:
                    passport_pages = set()
                    for d in passport_docs:
                        for p in (d.get("pages") or []):
                            passport_pages.add(int(p))

                    for d in page_docs:
                        if d.get("doc_type") != "other_documents":
                            continue
                        conf = float(d.get("confidence") or 0.0)
                        if conf >= 0.6:
                            continue
                        pages_list = d.get("pages") or []
                        if not pages_list:
                            continue
                        p0 = int(pages_list[0])
                        if any(abs(p0 - pp) <= 2 for pp in passport_pages):
                            d["doc_type"] = "passport"
                            d["needs_review"] = True
        except Exception as e:
            logger.warning(f"[Split] Passport page promotion heuristic failed: {e}")

    # Heuristic: prevent CV sections from being split into standalone docs.
    # If many pages are classified as cv_resume, then nearby low/medium-confidence
    # educational/experience/professional certificate pages are likely CV sections.
    if not exhaustive_page_scan:
        try:
            page_docs = [d for d in documents if (d.get("split_strategy") or "page") == "page"]
            cv_docs = [d for d in page_docs if d.get("doc_type") == "cv_resume"]
            if page_docs and cv_docs:
                cv_ratio = len(cv_docs) / max(1, len(page_docs))
                cv_pages = set(int(p) for d in cv_docs for p in (d.get("pages") or []))

                # Strong signal if 2+ pages are CV, or CV is a big share.
                if len(cv_docs) >= 2 or cv_ratio >= 0.4:
                    for d in page_docs:
                        dtype = d.get("doc_type") or "other_documents"
                        if dtype not in {"educational_documents", "experience_certificates", "certificates"}:
                            continue
                        conf = float(d.get("confidence") or 0.0)
                        # If the model is extremely confident it's a standalone doc, keep it.
                        if conf >= 0.92:
                            continue
                        pages_list = d.get("pages") or []
                        if not pages_list:
                            continue
                        p0 = int(pages_list[0])
                        if any(abs(p0 - cp) <= 1 for cp in cv_pages):
                            d["doc_type"] = "cv_resume"
                            d["needs_review"] = True
        except Exception as e:
            logger.warning(f"[Split] CV page promotion heuristic failed: {e}")

    # Phase 2: group consecutive full-page units (same doc_type) -> one PDF per group, split_strategy "grouped"
    if not exhaustive_page_scan:
        documents = group_consecutive_pages(documents, pdf_bytes, is_pdf)

    return {"success": True, "engine_used": engine_used, "documents": documents}
