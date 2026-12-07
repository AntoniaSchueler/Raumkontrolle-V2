# Raumkontrolle – Hugging-Face-Version

Streamlit-App zur Erprobung einer fotografischen Raumkontrolle für Raum 174 und Raum 204.

## Enthaltene Dateien

- `app.py` – Streamlit-Anwendung
- `requirements.txt` – Python-Abhängigkeiten
- `README.md` – diese Anleitung
- `.gitignore` – ignoriert lokale Daten und Python-Zwischendateien
- `.streamlit/config.toml` – Grundeinstellungen für Streamlit

## Verwendetes KI-Modell

Die App verwendet `openai/clip-vit-base-patch32` von Hugging Face:

https://huggingface.co/openai/clip-vit-base-patch32

**Die Modellgewichte sind nicht in dieser ZIP enthalten.** Beim ersten Start lädt `transformers` das vortrainierte Modell automatisch von Hugging Face herunter. Dafür benötigt der Streamlit-Server Internetzugang. Das Modell muss nicht manuell in GitHub hochgeladen werden.

## Vor dem ersten Einsatz unbedingt anpassen

Öffne `app.py` und suche nach `ROOM_PROMPTS`.

Ersetze die Platzhalter durch konkrete, sichtbare Merkmale der beiden Räume, zum Beispiel die Anordnung der Fenster, die Position der Tafel oder feste Einrichtungsgegenstände:

```python
ROOM_PROMPTS = {
    "Raum 174": "a photo of a classroom with ...",
    "Raum 204": "a photo of a classroom with ...",
}
```

Verwende nur Merkmale, die auf den Fotos tatsächlich erkennbar und zwischen den Räumen unterscheidbar sind. CLIP kann die Raumnummer nicht zuverlässig allein aus einem gewöhnlichen Raumfoto ableiten.

## Auf GitHub hochladen

1. ZIP-Datei entpacken.
2. Alle enthaltenen Dateien und den Ordner `.streamlit` in das Hauptverzeichnis des GitHub-Repositories hochladen.
3. In Streamlit Community Cloud als App-Datei `app.py` auswählen.
4. Streamlit installiert die Pakete aus `requirements.txt` und startet die App.

## Lokal testen (optional)

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Wichtige Einschränkungen

- CLIP ist ein allgemeines Bild-Text-Modell und wurde nicht speziell für diese beiden Klassenräume oder die Stuhlstellung trainiert.
- Die Prompts müssen an die echten Räume angepasst und die Ergebnisse mit unterschiedlichen Fotos überprüft werden.
- Die angezeigten Softmax-Werte sind keine kalibrierten Wahrscheinlichkeiten und garantieren keine Erkennungsgenauigkeit.
- Die App fordert mehrere Aufnahmen an; sie kann jedoch nicht technisch garantieren, dass die Fotos wirklich aus unterschiedlichen Perspektiven stammen.
- Vor einem echten schulischen Einsatz müssen Fehlklassifikationen, Datenschutz, Einwilligungen und die organisatorischen Abläufe geprüft werden.
- Die SQLite-Datenbank wird lokal im App-Verzeichnis unter `data/` angelegt. Bei Streamlit Cloud kann lokaler Speicher bei Neustarts oder Neu-Deployments verloren gehen.

## Modell-Lizenz und Hinweise

Bitte prüfe die Lizenz- und Nutzungsbedingungen auf der Hugging-Face-Modellseite vor einer Veröffentlichung oder einem produktiven Einsatz.
