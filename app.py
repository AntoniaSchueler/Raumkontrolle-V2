from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import sqlite3

import numpy as np
import streamlit as st
import torch
from PIL import Image
from transformers.models.clip.modeling_clip import CLIPModel
from transformers.models.clip.processing_clip import CLIPProcessor



# ============================================================
# 1. KONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
TIMEZONE = ZoneInfo("Europe/Berlin")
DATA_DIR = BASE_DIR / "data"
DATABASE = DATA_DIR / "raumkontrolle.db"

ROOMS = ("Raum 174", "Raum 204")

HF_MODEL_ID = "openai/clip-vit-base-patch32"

# Diese Beschreibungen muessen an sichtbare Merkmale der echten Raeume angepasst werden.
# CLIP kann die Raumnummer 174/204 nicht allein aus einer Zahl im Raumfoto erkennen.
ROOM_PROMPTS = {
    "Raum 174": "a photo of a classroom with [sichtbare Merkmale von Raum 174]",
    "Raum 204": "a photo of a classroom with [sichtbare Merkmale von Raum 204]",
}
CHAIR_PROMPTS = {
    "Stuehle hochgestellt": "a classroom where chairs are turned upside down and placed on top of desks",
    "Stuehle nicht hochgestellt": "a classroom where chairs are standing normally on the floor around desks",
}
LOGO_PATH = BASE_DIR / "logo.png"
ROOM_CONFIDENCE_MIN = 0.55
CHAIR_CONFIDENCE_MIN = 0.55
CHAIR_AGREEMENT_MIN = 0.75
MIN_PHOTOS = 2

st.set_page_config(
    page_title="Raumkontrolle",
    page_icon="🏫",
    layout="centered",
    initial_sidebar_state="collapsed",
)


# ============================================================
# 2. DESIGN
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --brand: #920D30;
        --brand-dark: #700A24;
        --brand-soft: #F8E9ED;
        --page: #F8F5F6;
        --ink: #343434;
        --muted: #71676A;
        --line: #E8D8DD;
    }

    .stApp {
        background: var(--page);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(248, 245, 246, 0.92);
    }

    .block-container {
        max-width: 820px;
        padding-top: 1.7rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        color: var(--brand) !important;
        letter-spacing: -0.02em;
    }

    h1 {
        font-weight: 750 !important;
    }

    p, label, .stMarkdown {
        color: var(--ink);
    }

    .hero {
        background: linear-gradient(135deg, #920D30 0%, #700A24 100%);
        color: white;
        padding: 1.35rem 1.5rem;
        border-radius: 18px;
        margin: 0.4rem 0 1.25rem 0;
        box-shadow: 0 8px 24px rgba(112, 10, 36, 0.14);
    }

    .hero h1 {
        color: white !important;
        margin: 0 0 0.35rem 0;
        font-size: 1.9rem;
    }

    .hero p {
        color: rgba(255,255,255,0.9);
        margin: 0;
        font-size: 0.98rem;
    }

    .soft-card {
        background: white;
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: 1rem 1.15rem;
        margin: 0.65rem 0;
    }

    .soft-note {
        background: var(--brand-soft);
        border-left: 4px solid var(--brand);
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin: 0.7rem 0 1rem 0;
    }

    .muted {
        color: var(--muted);
        font-size: 0.9rem;
    }

    .stButton > button {
        background: var(--brand);
        color: white;
        border: 1px solid var(--brand);
        border-radius: 10px;
        min-height: 2.8rem;
        font-weight: 650;
    }

    .stButton > button:hover {
        background: var(--brand-dark);
        color: white;
        border-color: var(--brand-dark);
    }

    .stButton > button:focus {
        box-shadow: 0 0 0 0.2rem rgba(146, 13, 48, 0.18);
    }

    [data-testid="stFileUploader"],
    [data-testid="stCameraInput"] {
        background: white;
        border: 1px dashed #C98A9C;
        border-radius: 13px;
        padding: 0.65rem;
    }

    [data-testid="stExpander"] {
        background: white;
        border: 1px solid var(--line);
        border-radius: 12px;
    }

    hr {
        border-color: var(--line);
    }

    @media (max-width: 640px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
            padding-top: 1rem;
        }
        .hero {
            padding: 1.1rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. DATENBANK
# ============================================================

def get_connection():
    """Oeffnet eine SQLite-Verbindung und legt den Datenordner bei Bedarf an."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DATABASE, timeout=30)


def init_database():
    """Legt die Tabelle fuer die taeglichen Raumkontrollen an."""
    with get_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS checks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                room TEXT NOT NULL,
                check_date TEXT NOT NULL,
                checked_at TEXT NOT NULL,
                chair_status TEXT NOT NULL,
                photo_count INTEGER NOT NULL,
                UNIQUE(room, check_date)
            )
            """
        )
        connection.commit()


def current_date():
    return datetime.now(TIMEZONE).date().isoformat()


def current_timestamp():
    return datetime.now(TIMEZONE).isoformat(timespec="seconds")


def save_check(room, chair_status, photo_count):
    """Speichert eine Kontrolle; pro Raum und Tag bleibt ein Eintrag bestehen."""
    if room not in ROOMS:
        raise ValueError("Unbekannter Raum.")

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO checks
                (room, check_date, checked_at, chair_status, photo_count)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(room, check_date) DO UPDATE SET
                checked_at = excluded.checked_at,
                chair_status = excluded.chair_status,
                photo_count = excluded.photo_count
            """,
            (room, current_date(), current_timestamp(), chair_status, int(photo_count)),
        )
        connection.commit()


def get_checked_rooms():
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT room FROM checks WHERE check_date = ?",
            (current_date(),),
        ).fetchall()
    return {row[0] for row in rows}


# ============================================================
# 4. LOGO UND MODELLDATEIEN
# ============================================================

def show_header():
    if LOGO_PATH.is_file():
        left, center, right = st.columns([1, 3, 1])
        with center:
            st.image(str(LOGO_PATH), use_container_width=True)

    st.markdown(
        """
        <div class="hero">
            <h1>Raumkontrolle</h1>
            <p>Gemeinsam für ordentliche und vorbereitete Klassenräume.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Hugging-Face-Modell wird geladen ...")
def load_hf_model():
    # AutoModel liest die Modellkonfiguration und lädt das passende CLIP-Modell.
    processor = AutoProcessor.from_pretrained(HF_MODEL_ID)
    model = AutoModel.from_pretrained(HF_MODEL_ID)
    model.eval()
    return model, processor


def predict(model_bundle, prompts, image):
    model, processor = model_bundle
    labels = list(prompts.keys())
    inputs = processor(
        text=list(prompts.values()),
        images=image.convert("RGB"),
        return_tensors="pt",
        padding=True
    )
    with torch.inference_mode():
        outputs = model(**inputs)
        scores = outputs.logits_per_image.softmax(dim=1)[0].cpu().numpy()

    probabilities = {label: float(scores[i]) for i, label in enumerate(labels)}
    best_label = max(probabilities, key=probabilities.get)
    return {
        "label": best_label,
        "confidence": probabilities[best_label],
        "probabilities": probabilities,
    }


def normalise_room(label):
    return label if label in ROOMS else None


def evaluate_photos(photos, chair_labels):
    """Mittelt die Stuhl-Wahrscheinlichkeiten ueber alle aufgenommenen Fotos."""
    if not photos:
        return None

    average_probabilities = {
        label: float(
            np.mean(
                [
                    photo["chair_probabilities"].get(label, 0.0)
                    for photo in photos
                ]
            )
        )
        for label in chair_labels
    }

    best_label = max(average_probabilities, key=average_probabilities.get)
    confidence = average_probabilities[best_label]

    agreement = sum(
        photo["chair_label"] == best_label for photo in photos
    ) / len(photos)

    label_text = best_label.casefold()
    chairs_are_up = ("hochgestellt" in label_text) or ("hoch" in label_text)

    return {
        "label": best_label,
        "confidence": confidence,
        "agreement": agreement,
        "chairs_are_up": chairs_are_up,
    }


# ============================================================
# 6. SESSION-STATUS
# ============================================================

def initialise_session_state():
    defaults = {
        "stage": "capture",
        "photos": [],
        "active_room": None,
        "camera_key": 0,
        "seen_hashes": set(),
        "notice": "",
        "chair_result": None,
    }

    for key, default_value in defaults.items():
        if key not in st.session_state:
            # Mutable Standardwerte nicht zwischen Sessions teilen.
            st.session_state[key] = (
                set(default_value) if isinstance(default_value, set)
                else list(default_value) if isinstance(default_value, list)
                else default_value
            )


def reset_app():
    st.session_state.stage = "capture"
    st.session_state.photos = []
    st.session_state.active_room = None
    st.session_state.camera_key += 1
    st.session_state.seen_hashes = set()
    st.session_state.notice = ""
    st.session_state.chair_result = None


# ============================================================
# 7. SEITENBEREICHE
# ============================================================

def show_model_setup_error(missing_files):
    st.error("Die KI-Modelldateien wurden nicht vollstaendig gefunden.")
    st.markdown("Bitte kontrolliere die folgenden Pfade im GitHub-Repository:")
    for path in missing_files:
        st.code(str(path.relative_to(BASE_DIR)))

    st.info(
        "Die Ordner- und Dateinamen muessen exakt uebereinstimmen. "
        "Die Datei `logo.png` ist optional; die vier KI-Dateien sind erforderlich."
    )


def load_application_models():
    try:
        model, processor = load_hf_model()
        return (model, processor), CHAIR_PROMPTS
    except Exception as error:
        st.error(
            "Das Hugging-Face-Modell konnte nicht geladen werden. "
            "Prüfe die Paketversionen und die Verbindung zu Hugging Face."
        )
        with st.expander("Technische Fehlermeldung"):
            st.exception(error)
        return None


def show_capture_page(models):
    st.markdown("### 1. Raum auswählen und fotografieren")
    st.markdown(
        '<div class="soft-note">Bitte wähle den Raum aus und fotografiere ihn '
        'aus mindestens zwei unterschiedlichen Perspektiven. Die KI prüft '
        'die Stuhlstellung. Die Raumnummer wird manuell ausgewählt, weil ein '
        'allgemeines vortrainiertes Modell die Identität dieser konkreten '
        'Räume nicht zuverlässig aus normalen Fotos ableiten kann.</div>',
        unsafe_allow_html=True,
    )

    chair_model, chair_prompts = models

    if st.session_state.notice:
        st.warning(st.session_state.notice)

    selected_room = st.selectbox(
        "Welcher Raum wird kontrolliert?",
        ROOMS,
        index=ROOMS.index(st.session_state.active_room)
        if st.session_state.active_room in ROOMS else 0,
        key="room_selector",
        disabled=bool(st.session_state.photos),
    )
    if not st.session_state.photos:
        st.session_state.active_room = selected_room

    perspective = st.selectbox(
        "Perspektive dieses Fotos",
        ["Vorne", "Hinten", "Links", "Rechts"],
        key=f"perspective_{st.session_state.camera_key}",
    )

    photo = st.camera_input(
        "Foto aufnehmen",
        key=f"camera_{st.session_state.camera_key}",
    )

    if photo is not None:
        image_bytes = photo.getvalue()
        digest = hashlib.sha256(image_bytes).hexdigest()

        if digest not in st.session_state.seen_hashes:
            try:
                image = Image.open(photo).convert("RGB")
                chair_result = predict(chair_model, chair_prompts, image)

                if chair_result["confidence"] < CHAIR_CONFIDENCE_MIN:
                    st.session_state.notice = (
                        "Die Stuhl-Erkennung ist unsicher. Bitte nimm ein "
                        "helleres oder besser ausgerichtetes Foto auf."
                    )
                elif any(
                    item.get("perspective") == perspective
                    for item in st.session_state.photos
                ):
                    st.session_state.notice = (
                        "Diese Perspektive wurde bereits aufgenommen. "
                        "Bitte wähle eine andere Perspektive."
                    )
                else:
                    st.session_state.active_room = selected_room
                    st.session_state.photos.append(
                        {
                            "room": selected_room,
                            "perspective": perspective,
                            "chair_label": chair_result["label"],
                            "chair_confidence": chair_result["confidence"],
                            "chair_probabilities": chair_result["probabilities"],
                        }
                    )
                    st.session_state.seen_hashes.add(digest)
                    st.session_state.notice = ""

                st.session_state.camera_key += 1
                st.rerun()

            except Exception as error:
                st.session_state.camera_key += 1
                st.session_state.notice = (
                    "Das Foto konnte nicht ausgewertet werden. "
                    "Bitte versuche es erneut."
                )
                with st.expander("Technische Fehlermeldung"):
                    st.code(str(error))
                st.rerun()
        else:
            st.info("Dieses Foto wurde bereits aufgenommen.")

    photos = st.session_state.photos
    if not photos:
        st.caption("Bisher wurde noch kein Foto erfolgreich ausgewertet.")
        return

    st.markdown("---")
    st.markdown("### 2. Aufnahme-Ergebnis")

    col_room, col_photos = st.columns(2)
    with col_room:
        st.metric("Ausgewählter Raum", st.session_state.active_room)
    with col_photos:
        st.metric("Ausgewertete Fotos", len(photos))

    for index, result in enumerate(photos, start=1):
        st.caption(
            f"Foto {index} · {result['perspective']}: "
            f"{result['chair_label']} "
            f"({result['chair_confidence']:.0%} Modellwert)"
        )

    evaluation = evaluate_photos(photos, list(chair_prompts.keys()))

    if len(photos) < MIN_PHOTOS:
        st.info(
            f"Bitte nimm noch {MIN_PHOTOS - len(photos)} Foto(s) "
            "aus einer anderen Perspektive auf."
        )
    elif evaluation is None:
        st.warning("Die Fotos konnten nicht zusammengefasst werden.")
    elif (
        evaluation["confidence"] < CHAIR_CONFIDENCE_MIN
        or evaluation["agreement"] < CHAIR_AGREEMENT_MIN
    ):
        st.warning(
            "Die Stuhl-Erkennung ist noch nicht eindeutig genug. "
            "Bitte nimm ein weiteres Foto aus einer anderen Perspektive auf."
        )
        st.caption(
            f"Durchschnittlicher Modellwert: {evaluation['confidence']:.0%} · "
            f"Übereinstimmung: {evaluation['agreement']:.0%}"
        )
    elif not evaluation["chairs_are_up"]:
        st.error(
            "Die Stühle wurden nicht als hochgestellt eingestuft. "
            "Bitte korrigiere den Raum und starte die Aufnahme erneut."
        )
    else:
        st.success("Die Stühle wurden als hochgestellt eingestuft.")
        st.caption(
            f"Durchschnittlicher Modellwert: {evaluation['confidence']:.0%} · "
            f"Übereinstimmung: {evaluation['agreement']:.0%}"
        )
        st.session_state.chair_result = evaluation["label"]
        st.session_state.stage = "confirm"
        st.rerun()

    if st.button("Aufnahme neu beginnen", use_container_width=True):
        reset_app()
        st.rerun()


def show_confirmation_page():
    st.markdown("### 3. Kontrolle bestaetigen")
    room = st.session_state.active_room

    st.markdown(
        f'<div class="soft-card"><strong>{room}</strong><br>'
        '<span class="muted">Die KI hat die Stuehle als hochgestellt erkannt. '
        'Bitte bestaetige die Kontrolle.</span></div>',
        unsafe_allow_html=True,
    )

    confirmed = st.checkbox("Ich bestaetige die Raumkontrolle.")

    if st.button(
        "Kontrolle verbindlich speichern",
        disabled=not confirmed,
        use_container_width=True,
    ):
        try:
            save_check(
                room,
                st.session_state.chair_result or "Hochgestellt",
                len(st.session_state.photos),
            )
            st.session_state.stage = "success"
            st.rerun()
        except Exception as error:
            st.error("Die Kontrolle konnte nicht gespeichert werden.")
            with st.expander("Technische Fehlermeldung"):
                st.code(str(error))

    if st.button("Zurueck zur Aufnahme", use_container_width=True):
        st.session_state.stage = "capture"
        st.rerun()


def show_success_page():
    st.markdown(
        """
        <div class="soft-card">
            <h2>Kontrolle erfolgreich gespeichert</h2>
            <p>Der Raum wurde als ordentlich erkannt. Vielen Dank fuer die
            Unterstuetzung und dafuer, unsere Raeume sauber und vorbereitet
            zu halten!</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Weitere Raumkontrolle", use_container_width=True):
        reset_app()
        st.rerun()


def show_daily_overview():
    with st.expander("Tagesuebersicht", expanded=False):
        try:
            checked_rooms = get_checked_rooms()

            for room in ROOMS:
                if room in checked_rooms:
                    st.success(f"{room}: Heute kontrolliert")
                else:
                    st.warning(f"{room}: Heute noch nicht kontrolliert")

            st.caption(
                "Die Uebersicht zeigt nur den Kontrollstatus und keine Namen "
                "von Schuelerinnen, Schuelern oder Lehrkraeften."
            )
        except Exception as error:
            st.error("Die Tagesuebersicht konnte nicht geladen werden.")
            with st.expander("Technische Fehlermeldung"):
                st.code(str(error))


# ============================================================
# 8. HAUPTPROGRAMM
# ============================================================

def main():
    initialise_session_state()

    try:
        init_database()
    except Exception as error:
        st.error("Die Datenbank konnte nicht initialisiert werden.")
        with st.expander("Technische Fehlermeldung"):
            st.code(str(error))
        st.stop()

    show_header()
    if st.session_state.stage == "capture":
        models = load_application_models()
        if models is not None:
            show_capture_page(models)

    elif st.session_state.stage == "confirm":
        show_confirmation_page()

    elif st.session_state.stage == "success":
        show_success_page()

    else:
        st.session_state.stage = "capture"
        st.rerun()

    st.markdown("---")
    show_daily_overview()
    st.caption("Raumkontrolle · Speicherung der Tageskontrolle ohne Namen")
