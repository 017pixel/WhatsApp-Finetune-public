# Changelog

## [2.2.0] - 2026-12-29

### Erstellt
- Öffentliche Ausgabe mit synthetischen Testdaten und zwei Projektskills.

### Verändert
- ZIP-Import erkennt verschachtelte Chatdateien, UTF-8-BOM und vierstellige Jahreszahlen.
- Mehrdeutige Exporte und Chattexte über 128 MiB werden abgewiesen.
- Bei uneindeutigen Namen wird keine Person automatisch ausgewählt.
- Gruppenstatistiken und Medienfilter benötigen weniger Durchläufe.

### Gelöscht
- Private Beispiele und die feste Namensanzeige im Modellchat.

## [2.1.1] - 2026-09-12

### Erstellt
- Automatischer Wechsel in die Projekt-Umgebung beim Start ohne venv

### Behoben
- Chat und Menue stuerzten mit dem System-Python in defektem Paket-Mix ab
- Abhaengigkeitspruefung meldet defekte Pakete klar statt mit Traceback abzustuerzen

## [2.1.0] - 2026-09-10

### Erstellt
- Hilfe-Menuepunkt 7 mit Schnellstart, Menueerklaerung, Dateipfaden und Troubleshooting
- Status-Heartbeats waehrend Chat-Parsing, Dataset-Aufbau und Modellladen
- Start-Limits im systemd-Service verhindern endlose Neustartschleifen
- Schutz vor dem Ueberschreiben eines laufenden Trainings im Assistenten
- Teilnehmerliste sortiert gueltige Personen zuerst nach Nachrichtenzahl
- Regressionstests fuer Adapter-Speichern, Status-Heartbeat und Hilfeanzeige

### Veraendert
- Adapter-Speichern nutzt den Tokenizer direkt und laeuft nach dem Training fehlerfrei durch
- Chat laden beruecksichtigt GPUs ohne bfloat16 und nutzt automatisch float16
- Status einmalig mit --status, live mit --watch statt endloser Warteschleife
- General-DE-Mix laedt standardmaessig OpenAssistant und zeigt den echten Anteil
- meta.json bleibt auch beim Hintergrund-Fallback mit dem Live-Status synchron
- Modellloeschen zeigt die Liste nur einmal, SoftClose und Live-Status bleiben erhalten

### Behoben
- Jeder Trainingslauf stuerzte am Ende beim Speichern des Tokenizers ab
- Der Service startete das Training dadurch bis zu 373-mal neu und verschwendete GPU-Zeit
- Chat lud den Adapter ueber PeftModel und stuerzte auf den gepatchten Gemma4-Layern ab
- Chat nutzte abweichende Spezialtokens und antwortete im Assistenten-Stil statt im Zielstil
- Veraltete PID-Dateien konnten fremde Prozesse treffen und werden jetzt geprueft
- Resume Auto startet ohne Checkpoints sauber neu statt in einer Schleife zu haengen
- Modellladen auf GPUs ohne bfloat16 liess jeden Start abstuerzen

## [2.0.0] - 2026-09-07

### Erstellt
- Zentrale V2-Versionierung mit CLI-Versionsausgabe in Trainer, Manager und Benchmark
- GPU-freier Core-Benchmark sowie optionaler Vergleich mehrerer Transformers-Modelle
- GitHub Actions fuer Python 3.10, 3.11 und 3.12 mit Syntax-, CLI- und Pytest-Pruefungen
- Checkpoint- und Resume-Workflow mit Status-Heartbeats, ETA und begrenzter Checkpoint-Aufbewahrung
- Erweiterte V2-Tests fuer Mehrdatei-Chats, atomare Dateien, Dataset-Splits und Benchmark-Metriken

### Veraendert
- CLI nimmt mehrere ZIP-Dateien, Verzeichnisse und rekursive Globs an und validiert sie vor dem Modell-Laden
- Parser verarbeitet zusaetzliche WhatsApp-Exportformate und baut Trainingspaare getrennt je Chat
- Dataset-Splits sind reproduzierbar, dedupliziert und auch bei kleinen Testmengen gueltig
- Manager und systemd-Service sind fuer lange Laeufe mit Neustarts, Zeitlimits und atomaren Metadaten robuster
- Trainingsabhaengigkeiten enthalten TRL, PEFT und Safetensors explizit fuer reproduzierbare Installationen

### Geloescht
- Kuenstliche Paare ueber die Grenze zweier verschiedener Chats entfernt
- Breiter Medienfilter entfernt, der normale Nachrichten mit dem Wort "weggelassen" verwarf
- Nicht-atomare Statusdatei-Schreibvorgaenge aus dem Trainingspfad entfernt
- Systemd-Einstellung `Restart=no` entfernt
- Fragile Auswahl einzelner Checkpoint-Verzeichnisse ohne numerische Pruefung entfernt

## [1.0.0] - 2026-05-31

### Erstellt
- WhatsApp Chat Parser fuer .zip Export-Dateien mit Regex und Multi-Line Support
- Dataset Builder mit Single-Turn und Multi-Turn Konversations-Paaren
- Gemma 4 E2B QLoRA Fine-Tuning Pipeline via Unsloth
- Terminal Chat Interface mit Session-History und System-Prompt
- main_manager.py mit interaktivem Menue und Trainings-Assistent
- Multi-Chat Training mit Teilnehmer-Intersection-Check
- Systemd Service Integration fuer Headless-Training auf Linux-Servern
- OpenAssistant Deutsche Konversations-Daten fuer Anti-Catastrophic-Forgetting
- Live Training-Progress mit Status-Datei und Auto-Refresh
- Pytest Test-Suite mit 24 Tests fuer Parser und Manager

### Veraendert
- Modell von Gemma 3 4B auf Gemma 4 E2B fuer bessere Deutsche Sprachunterstuetzung umgestellt
- Adapter-basiertes Speichern statt Full-Model-Export

### Geloescht
- HuggingFace Token-Anforderung entfernt (Gemma 4 = Apache 2.0 Lizenz)
- DataCollatorForCompletionOnlyLM durch Standard-SFTTrainer-Verhalten ersetzt
