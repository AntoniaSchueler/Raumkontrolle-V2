# Raumkontrolle – Hugging Face / CLIP

## Dateien
- `app.py`: Streamlit-Anwendung
- `requirements.txt`: benötigte Python-Pakete

## Start
In Streamlit Community Cloud das Repository verbinden und `app.py` als Hauptdatei auswählen.

Das Modell `openai/clip-vit-base-patch32` wird beim ersten Start automatisch von Hugging Face geladen. Die Modellgewichte liegen deshalb nicht in diesem Repository.

## Wichtiger Hinweis zur Raumauswahl
CLIP ist ein allgemeines Bild-Text-Modell. Ohne eigens erstellte Beispiele oder charakteristische Beschreibungen kann es Raum 174 und Raum 204 nicht zuverlässig anhand normaler Raumfotos auseinanderhalten. Daher wird der Raum in dieser Version bewusst manuell ausgewählt. CLIP bewertet die Stuhlstellung.

Die Modellwerte sind keine kalibrierten Wahrscheinlichkeiten. Vor einem realen Einsatz müssen die Ergebnisse mit vielen eigenen Raumfotos geprüft und die Schwellenwerte angepasst werden.
