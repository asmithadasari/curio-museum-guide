"""
One-time setup script to fetch Ancient Egyptian Open Access (CC0) artifacts
from the Metropolitan Museum of Art Collection API, save them to data/artifacts.json,
chunk and embed their text with all-MiniLM-L6-v2, and load them into ChromaDB.

If the Met Museum API is unreachable, falls back to the curated local dataset.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import chromadb
import httpx

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import ARTIFACTS_PATH, CHROMA_COLLECTION_NAME, CHROMA_PATH  # noqa: E402
from backend.rag import embed_texts  # noqa: E402

MET_OBJECT_URL = "https://collectionapi.metmuseum.org/public/collection/v1/objects/{object_id}"

# 22 verified Metropolitan Museum of Art Open Access (CC0) Egyptian Art highlights
TARGET_OBJECT_IDS: list[int] = [
    547802,  # The Temple of Dendur
    544227,  # Hippopotamus ("William")
    544442,  # Sphinx of Hatshepsut
    544450,  # Seated Statue of Hatshepsut
    543864,  # Guardian Figure
    544214,  # Travelling Boat being Rowed
    544256,  # Model of a Porch and Garden
    544514,  # Fragment of a Queen's Face
    544498,  # Sphinx of Amenhotep III
    544692,  # Haremhab as a Scribe of the King
    544740,  # Yuny and His Wife Renenutet
    543909,  # Reserve head
    544075,  # Statue of Anubis as a recumbent canid
    544184,  # Face of Senwosret III
    544320,  # Stela of the Steward Mentuwoser
    544519,  # Mechanical Dog
    544776,  # Votive stela of Userhat
    546194,  # Arched Harp (shoulder harp)
    543936,  # Palm Column of Sahure
    544880,  # Donation Stela of Shabaqo
    547683,  # Scarab Inscribed for Queen Ahmose
    548349,  # Ritual Scene with Senwosret I
]

CURATORIAL_NOTES: dict[str, str] = {
    "547802": (
        "Built in Lower Nubia under the Roman emperor Augustus and completed by 10 CE, "
        "this complete sandstone temple honors the goddess Isis of Philae alongside two deified "
        "local Nubian brothers, Pedesi and Pihor. Egypt gifted the temple to the United States in 1965 "
        "in gratitude for American assistance during UNESCO's international campaign to save Nubian "
        "monuments from the rising waters of the Aswan High Dam. It was awarded to The Met in 1967 "
        "and reassembled in Gallery 131 beside a reflecting pool evoking the Nile."
    ),
    "544227": (
        "Affectionately nicknamed 'William' by the museum's visitors, this Middle Kingdom blue-green "
        "faience hippopotamus statuette was excavated from the tomb of the steward Senbi II at Meir. "
        "The hippopotamus's body is painted with river lotus plants and marsh blossoms symbolizing the "
        "Nile habitat and the regenerative power of rebirth. Because hippopotamuses could be dangerous "
        "to boats and crops, ancient Egyptians sometimes broke three of the figurine's legs before "
        "placing it in a tomb to prevent it from harming the deceased in the afterlife."
    ),
    "544442": (
        "This monumental red granite sphinx depicts the female pharaoh Hatshepsut combining the body "
        "of a lion with a human head wearing the royal nemes headdress and false beard. Discovered in "
        "fragments by The Met's Egyptian Expedition at Deir el-Bahri, the sphinx originally flanked "
        "the processional causeway leading to Hatshepsut's mortuary temple. After Hatshepsut's death, "
        "later rulers smashed and buried the sculpture in a quarry, from which archaeologists painstakingly "
        "recovered and reassembled the surviving granite pieces."
    ),
    "544450": (
        "Carved from hard indurated limestone and once heightened with paint, this life-size seated "
        "statue portrays Hatshepsut in a ceremonial jubilee robe and royal nemes headcloth. Inscriptions "
        "on the throne base record both feminine grammatical endings and royal pharaonic titles, "
        "reflecting how Hatshepsut balanced her identity as a woman with the traditional visual "
        "conventions of Egyptian kingship. The statue stood inside a sanctuary at her mortuary temple "
        "at Deir el-Bahri."
    ),
    "543864": (
        "Standing nearly six feet tall in painted cedar wood, this royal guardian figure was found "
        "in a burial pit near the pyramid of Amenemhat I at Lisht. Wearing a royal kilt, divine beard, "
        "and white crown of Upper Egypt—paired with a twin figure wearing the red crown of Lower Egypt—"
        "the statue embodies the king's eternal life force (ka). It was created to stand watch beside "
        "the royal burial and protect the tomb from hostile forces."
    ),
    "544214": (
        "This painted wooden model boat comes from the undisturbed secret chamber (serdab) inside "
        "the tomb of Meketre, a high royal chancellor at Thebes during the early Middle Kingdom. "
        "Twelve oarsmen sit in two rows propelling the vessel north down the Nile, while a helmsman "
        "steers at the stern and Meketre himself sits beneath a canopy listening to a blind harpist "
        "and a singer. Funerary boat models ensured the deceased could travel eternally between "
        "sacred pilgrimage sites such as Abydos."
    ),
    "544256": (
        "Discovered in the tomb of the chancellor Meketre at Thebes, this painted wooden architectural "
        "model recreates a peaceful country estate courtyard. Slender papyrus-capital columns support "
        "a shaded porch overlooking a copper-lined rectangular pool surrounded by sycamore fig trees. "
        "Such models were buried with wealthy Middle Kingdom officials to guarantee comfort, shade, "
        "and fresh fruit in the afterlife."
    ),
    "544514": (
        "Sculpted from rare, luminous yellow jasper—a stone prized for its resemblance to sunlit "
        "golden flesh—this exquisite fragment preserves the lower face, full lips, and subtle chin "
        "of an Eighteenth Dynasty royal woman. Dating to the late reign of Amenhotep III or the "
        "Amarna Period, the fragment is widely associated with Queen Tiye or Queen Nefertiti. "
        "The polished stone demonstrates extraordinary mastery of carving an exceptionally hard mineral."
    ),
    "544498": (
        "Molded in brilliant turquoise-blue faience, this small sphinx represents Pharaoh Amenhotep III "
        "offering two globular nu-jars to a deity while resting on a plinth decorated with a stylized "
        "rebus for 'all foreign lands.' A travertine tenon beneath the base indicates it may have "
        "belonged to a larger ceremonial temple model or composite royal standard."
    ),
    "544692": (
        "Before ascending the throne as the last king of Dynasty 18, Haremhab served as general and "
        "chief royal deputy under Tutankhamun. This granodiorite statue depicts him seated cross-legged "
        "in the humble pose of a scribe, holding an unrolled papyrus scroll inscribed with a hymn to "
        "Thoth, god of wisdom and writing. A small golden-era amulet on his chest and ink palette over "
        "his shoulder emphasize literacy as a mark of elite leadership."
    ),
    "544740": (
        "Found in the tomb of Yuny, chief royal scribe and overseer of priests at Asyut, this "
        "painted limestone pair statue portrays Yuny seated beside his wife Renenutet. Yuny wears a "
        "pleated ceremonial garment and holds a folded cloth, while Renenutet rests one arm affectionately "
        "around her husband's shoulder and holds a sistrum rattle associated with the goddess Hathor. "
        "Traces of original black, red, and yellow pigment survive on their wigs and jewelry."
    ),
    "543909": (
        "Carved from fine white limestone during the Old Kingdom, 'reserve heads' were placed inside "
        "burial shafts at Giza rather than in the offering chapel above ground. Sculptors rendered the "
        "individual's facial structure with striking naturalism while closely cropping the ears and hair. "
        "Egyptologists believe these spare heads served as an eternal substitute or magical anchor for "
        "the deceased's spirit should the mummy be damaged."
    ),
    "544075": (
        "This limestone sculpture depicts Anubis, the jackal-headed guardian of cemeteries and patron "
        "of mummification, crouched alertly with ears raised and tail hanging forward. Originally "
        "painted deep black—the symbolic color of fertile Nile silt and nocturnal rebirth—the statue "
        "would have guarded a temple entrance or sacred shrine during Egypt's Late to Ptolemaic periods."
    ),
    "544184": (
        "Unlike earlier idealized royal portraits, sculptures of Middle Kingdom king Senwosret III "
        "convey weighty introspection and psychological realism. Carved in glowing red quartzite, this "
        "fragmentary face displays heavy-lidded eyes, furrowed brows, and deep lines beside the mouth. "
        "Art historians view this austere style as expressing the heavy burden and vigilance of kingship."
    ),
    "544320": (
        "Erected in the sacred pilgrimage city of Abydos, this finely carved limestone funerary stela "
        "commemorates Mentuwoser, a high steward under King Senwosret I. Painted sunken reliefs show "
        "Mentuwoser seated before a heaped offering table surrounded by family members. The hieroglyphic "
        "autobiography boasts of his generosity toward widows, his honesty in managing royal granaries, "
        "and his devotion to the pharaoh."
    ),
    "544519": (
        "Carved from elephant ivory with traces of dark paint, this playful miniature hunting hound "
        "originally formed a mechanical toy with a hinged lower jaw. Pulling a small lever beneath "
        "the dog's neck opens and closes its mouth to reveal sharp red-painted teeth. Created during "
        "the opulent reign of Amenhotep III, it reveals both elite court amusement and the skill of "
        "New Kingdom ivory carvers."
    ),
    "544776": (
        "Dedicated by Userhat, an overseer of the royal harem during the late Eighteenth Dynasty, "
        "this painted limestone stela depicts Userhat and his wife kneeling in adoration before Osiris "
        "and Isis. Bright mineral pigments—red ochre, Egyptian blue, and yellow—preserve vivid details "
        "of their floral broad collars and offering vessels filled with lotus blossoms."
    ),
    "546194": (
        "This graceful wooden shoulder harp was played by resting the curved soundbox against the "
        "musician's shoulder while plucking strings stretched from the neck to a toggle bar. Used "
        "in banquets, religious processions, and funerary ceremonies, arched harps provided gentle "
        "melodic accompaniment to poetry and hymns honoring the gods and ancestors."
    ),
    "543936": (
        "Monolithic red granite columns topped with stylized date-palm fronds supported the courtyard "
        "colonnade of King Sahure's pyramid mortuary complex at Abusir. In Old Kingdom temple design, "
        "stone columns mimicked living palms and papyrus reeds so the sanctuary functioned as a "
        "permanent stone grove linking earth, kingship, and sky."
    ),
    "544880": (
        "Inscribed in hieratic and hieroglyphs during the Kushite Dynasty 25, this limestone stela "
        "records a royal land grant made by King Shabaqo to a local temple priesthood. Donation stelae "
        "served as permanent legal deeds protected by divine witness, depicting the king presenting "
        "the hieroglyph for 'field' to the temple deities."
    ),
    "547683": (
        "Mounted in a delicate gold bezel ring setting, this glazed steatite scarab is inscribed "
        "with the name and titles of Queen Ahmose, mother of Pharaoh Hatshepsut. Scarab beetles, "
        "associated with the morning sun god Khepri and cosmic renewal, were worn both as protective "
        "amulets and as personal administrative seals."
    ),
    "548349": (
        "This finely carved limestone relief fragment shows Pharaoh Senwosret I participating in "
        "temple rituals, wearing ceremonial regalia while embraced or blessed by deities. Delicate "
        "raised relief carving and surviving mineral pigments reflect the revival of classic Old "
        "Kingdom artistic standards during the early Middle Kingdom."
    ),
}

FALLBACK_ARTIFACTS: list[dict[str, str]] = [
    {
        "id": "547802",
        "title": "The Temple of Dendur",
        "date": "completed by 10 CE",
        "culture": "Roman Period, Egypt (Lower Nubia)",
        "medium": "Aeolian sandstone",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["547802"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/DP240337.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/547802",
    },
    {
        "id": "544227",
        "title": 'Hippopotamus ("William")',
        "date": "ca. 1961–1878 B.C.",
        "culture": "Middle Kingdom, Dynasty 12, Egypt (Meir)",
        "medium": "Faience",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["544227"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/DP248993.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/544227",
    },
    {
        "id": "544442",
        "title": "Sphinx of Hatshepsut",
        "date": "ca. 1473–1458 BCE",
        "culture": "New Kingdom, Dynasty 18, Egypt (Deir el-Bahri)",
        "medium": "Granite, paint",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["544442"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/DP-24216-003.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/544442",
    },
    {
        "id": "544450",
        "title": "Seated Statue of Hatshepsut",
        "date": "ca. 1473–1458 BCE",
        "culture": "New Kingdom, Dynasty 18, Egypt (Deir el-Bahri)",
        "medium": "Indurated limestone, paint",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["544450"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/DP-24215-002.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/544450",
    },
    {
        "id": "543864",
        "title": "Guardian Figure",
        "date": "ca. 1919–1885 B.C.",
        "culture": "Middle Kingdom, Dynasty 12, Egypt (Lisht)",
        "medium": "Cedar wood, plaster, paint",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["543864"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/DP330260.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/543864",
    },
    {
        "id": "544214",
        "title": "Travelling Boat being Rowed",
        "date": "ca. 1981–1975 B.C.",
        "culture": "Middle Kingdom, Dynasty 12, Egypt (Thebes)",
        "medium": "Wood, paint, gesso, linen twine and linen fabric",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["544214"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/DP249000.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/544214",
    },
    {
        "id": "544256",
        "title": "Model of a Porch and Garden",
        "date": "ca. 1981–1975 B.C.",
        "culture": "Middle Kingdom, Dynasty 12, Egypt (Thebes)",
        "medium": "Wood, paint, copper",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["544256"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/DP350592.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/544256",
    },
    {
        "id": "544514",
        "title": "Fragment of a Queen's Face",
        "date": "ca. 1386–1330 BCE",
        "culture": "New Kingdom, Dynasty 18, Egypt",
        "medium": "Yellow jasper",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["544514"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/DP355835.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/544514",
    },
    {
        "id": "544498",
        "title": "Sphinx of Amenhotep III, possibly from a Model of a Temple",
        "date": "ca. 1386–1347 BCE",
        "culture": "New Kingdom, Dynasty 18, Egypt",
        "medium": "Faience, remains of a travertine (Egyptian alabaster) tenon",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["544498"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/DT539.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/544498",
    },
    {
        "id": "544692",
        "title": "Haremhab as a Scribe of the King",
        "date": "ca. 1328–1314 BCE",
        "culture": "New Kingdom, Dynasty 18, Egypt (Memphis)",
        "medium": "Granodiorite",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["544692"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/DP238391.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/544692",
    },
    {
        "id": "544740",
        "title": "Yuny and His Wife Renenutet",
        "date": "ca. 1299–1290 BCE",
        "culture": "New Kingdom, Dynasty 19, Egypt (Asyut)",
        "medium": "Limestone, paint",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["544740"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/DT549.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/544740",
    },
    {
        "id": "543909",
        "title": "Reserve head",
        "date": "ca. 2551–2528 BCE",
        "culture": "Old Kingdom, Dynasty 4, Egypt (Giza)",
        "medium": "Limestone",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["543909"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/48.156(1).JPG",
        "source_url": "https://www.metmuseum.org/art/collection/search/543909",
    },
    {
        "id": "544075",
        "title": "Statue of Anubis as a recumbent canid",
        "date": "343–30 BCE",
        "culture": "Late to Ptolemaic Period, Egypt",
        "medium": "Limestone, originally painted black",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["544075"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/DP228716.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/544075",
    },
    {
        "id": "544184",
        "title": "Face of Senwosret III",
        "date": "ca. 1878–1840 B.C.",
        "culture": "Middle Kingdom, Dynasty 12, Egypt",
        "medium": "Red quartzite",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["544184"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/DP323868.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/544184",
    },
    {
        "id": "544320",
        "title": "Stela of the Steward Mentuwoser",
        "date": "ca. 1944 B.C.",
        "culture": "Middle Kingdom, Dynasty 12, Egypt (Abydos)",
        "medium": "Limestone, paint",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["544320"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/DP322064.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/544320",
    },
    {
        "id": "544519",
        "title": "Mechanical Dog",
        "date": "ca. 1386–1347 BCE",
        "culture": "New Kingdom, Dynasty 18, Egypt",
        "medium": "Ivory (elephant), paint",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["544519"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/0227r2_SEC501K.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/544519",
    },
    {
        "id": "544776",
        "title": "Votive stela of Userhat",
        "date": "ca. 1328–1300 BCE",
        "culture": "New Kingdom, Dynasty 18, Egypt",
        "medium": "Limestone, paint",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["544776"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/DP226728.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/544776",
    },
    {
        "id": "546194",
        "title": "Arched Harp (shoulder harp)",
        "date": "ca. 1386–1300 BCE",
        "culture": "New Kingdom, Dynasty 18, Egypt",
        "medium": "Wood",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["546194"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/DP302724.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/546194",
    },
    {
        "id": "543936",
        "title": "Palm Column of Sahure",
        "date": "ca. 2458–2446 BCE",
        "culture": "Old Kingdom, Dynasty 5, Egypt (Abusir)",
        "medium": "Granite",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["543936"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/10.175.137_EGDP011910.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/543936",
    },
    {
        "id": "544880",
        "title": "Donation Stela of Shabaqo",
        "date": "ca. 705–690 BCE",
        "culture": "Third Intermediate Period, Dynasty 25, Egypt",
        "medium": "Limestone",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["544880"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/LC-55_144_6_EGDP031744.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/544880",
    },
    {
        "id": "547683",
        "title": "Scarab Inscribed for Queen Ahmose",
        "date": "ca. 1504–1491 BCE",
        "culture": "New Kingdom, Dynasty 18, Egypt",
        "medium": "Gold, glazed steatite",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["547683"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/36.3.15_EGDP021168.jpg",
        "source_url": "https://www.metmuseum.org/art/collection/search/547683",
    },
    {
        "id": "548349",
        "title": "Ritual Scene with Senwosret I",
        "date": "ca. 1961–1917 B.C.",
        "culture": "Middle Kingdom, Dynasty 12, Egypt",
        "medium": "Limestone, paint",
        "department": "Egyptian Art",
        "description": CURATORIAL_NOTES["548349"],
        "image_url": "https://images.metmuseum.org/CRDImages/eg/web-large/EG14.3.6.JPG",
        "source_url": "https://www.metmuseum.org/art/collection/search/548349",
    },
]


def _compose_description(obj: dict[str, Any]) -> str:
    oid = str(obj["objectID"])
    parts: list[str] = []

    if oid in CURATORIAL_NOTES:
        parts.append(CURATORIAL_NOTES[oid])

    meta_facts = []
    if obj.get("reign"):
        meta_facts.append(f"Reign: {obj['reign']}.")
    if obj.get("dimensions"):
        meta_facts.append(f"Dimensions: {obj['dimensions']}.")
    location_bits = [
        b for b in [obj.get("country"), obj.get("region"), obj.get("subregion"), obj.get("locale")] if b
    ]
    if location_bits:
        meta_facts.append(f"Provenance: {', '.join(location_bits)}.")
    if obj.get("excavation"):
        meta_facts.append(f"Excavation: {obj['excavation']}.")
    if obj.get("creditLine"):
        meta_facts.append(f"Credit: {obj['creditLine']}.")
    if obj.get("GalleryNumber"):
        meta_facts.append(f"Displayed in Met Gallery {obj['GalleryNumber']}.")

    if meta_facts:
        parts.append(" ".join(meta_facts))

    return "\n\n".join(parts).strip()


def _compose_culture(obj: dict[str, Any]) -> str:
    if obj.get("culture"):
        return str(obj["culture"])
    bits = [b for b in [obj.get("period"), obj.get("dynasty"), obj.get("country")] if b]
    return ", ".join(bits) if bits else "Ancient Egypt"


async def _fetch_single_object(client: httpx.AsyncClient, oid: int) -> dict[str, str] | None:
    url = MET_OBJECT_URL.format(object_id=oid)
    resp = await client.get(url, timeout=12)
    resp.raise_for_status()
    obj = resp.json()

    image_url = obj.get("primaryImageSmall") or obj.get("primaryImage") or ""
    title = (obj.get("title") or "").strip()
    if not obj.get("isPublicDomain") or not image_url or not title:
        return None

    description = _compose_description(obj)
    if not description:
        return None

    return {
        "id": str(obj["objectID"]),
        "title": title,
        "date": obj.get("objectDate") or "Date unknown",
        "culture": _compose_culture(obj),
        "medium": obj.get("medium") or "Unknown medium",
        "department": obj.get("department") or "Egyptian Art",
        "description": description,
        "image_url": image_url,
        "source_url": obj.get("objectURL") or f"https://www.metmuseum.org/art/collection/search/{oid}",
    }


async def fetch_met_artifacts() -> list[dict[str, str]]:
    headers = {"User-Agent": "CurioMuseumGuide/1.0"}
    async with httpx.AsyncClient(headers=headers) as client:
        tasks = [_fetch_single_object(client, oid) for oid in TARGET_OBJECT_IDS]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    artifacts: list[dict[str, str]] = []
    for res in results:
        if isinstance(res, dict):
            artifacts.append(res)
    return artifacts


def split_text_into_chunks(text: str, max_chars: int = 420, overlap: int = 80) -> list[str]:
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return [clean] if clean else []

    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(start + max_chars, len(clean))
        if end < len(clean):
            last_period = clean.rfind(". ", start, end)
            if last_period > start + max_chars // 2:
                end = last_period + 1
        chunk = clean[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
    return chunks


def build_artifact_chunks(artifact: dict[str, str]) -> list[str]:
    header_chunk = (
        f"Artifact Title: {artifact['title']}. "
        f"Date / Era: {artifact['date']}. "
        f"Culture / Origin: {artifact['culture']}. "
        f"Material / Medium: {artifact['medium']}. "
        f"Museum Department: {artifact['department']}."
    )
    desc_chunks = split_text_into_chunks(artifact["description"], max_chars=420, overlap=80)
    prefixed_desc = [f"{artifact['title']} — {chunk}" for chunk in desc_chunks]
    return [header_chunk, *prefixed_desc]


def load_into_chromadb(artifacts: list[dict[str, str]]) -> int:
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    # Recreate collection cleanly so re-seeding never leaves stale chunks
    try:
        client.delete_collection(name=CHROMA_COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for artifact in artifacts:
        chunks = build_artifact_chunks(artifact)
        for idx, chunk_text in enumerate(chunks):
            ids.append(f"{artifact['id']}_chunk_{idx}")
            documents.append(chunk_text)
            metadatas.append(
                {
                    "exhibit_id": str(artifact["id"]),
                    "title": artifact["title"],
                    "chunk_index": idx,
                    "source_url": artifact["source_url"],
                }
            )

    embeddings = embed_texts(documents)
    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return len(documents)


def main() -> None:
    ARTIFACTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    artifacts: list[dict[str, str]] = []

    print("Fetching Ancient Egyptian Open Access artifacts from The Met Collection API...")
    try:
        artifacts = asyncio.run(fetch_met_artifacts())
    except Exception as exc:
        print(f"Met API request failed ({exc}); using fallback dataset.")

    if len(artifacts) < 15:
        if ARTIFACTS_PATH.exists():
            print("Met API unreachable or incomplete; loading existing data/artifacts.json fallback.")
            with open(ARTIFACTS_PATH, "r", encoding="utf-8") as f:
                artifacts = json.load(f)
        else:
            print("Met API unreachable or incomplete; writing built-in fallback data/artifacts.json.")
            artifacts = FALLBACK_ARTIFACTS
            with open(ARTIFACTS_PATH, "w", encoding="utf-8") as f:
                json.dump(artifacts, f, indent=2, ensure_ascii=False)
    else:
        with open(ARTIFACTS_PATH, "w", encoding="utf-8") as f:
            json.dump(artifacts, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(artifacts)} artifacts from Met API to {ARTIFACTS_PATH}.")

    total_chunks = load_into_chromadb(artifacts)
    print(f"Loaded {total_chunks} embedded chunks across {len(artifacts)} artifacts into ChromaDB at {CHROMA_PATH}.")


if __name__ == "__main__":
    main()

