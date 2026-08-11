# Forschungsbericht: Rotationsrobuste Gesichtserkennung in Immich

**Stand:** 11. August 2026
**Status:** Literatur- und Integrationsrecherche; keine Modellqualifikation und keine Produktionsänderung

## Kurzfassung

Immich ist seit der aktuellen ML-Überarbeitung nicht mehr von der Python-Laufzeitbibliothek `insightface` abhängig. Die Gesichtserkennung bleibt auf Modellebene jedoch eng mit InsightFace verbunden: Der Standard `buffalo_l` kombiniert weiterhin einen SCRFD-10GF-Detektor mit fünf Landmarken und ein ResNet50-Erkennungsmodell. Detektion und Erkennung besitzen getrennte Immich-Klassen, werden aber über denselben Modellpaketnamen ausgewählt.

SCRFD ist weiterhin ein sehr guter produktiver Detektor mit einem starken Verhältnis aus Genauigkeit, Modellgröße und Geschwindigkeit. Er ist aber weder ein eindeutiger allgemeiner State-of-the-Art-Detektor noch speziell für beliebige 360-Grad-Rollrotationen oder extreme Profilansichten optimiert. Die üblichen WIDER-FACE-Werte beantworten diese Rotationsfrage nur unzureichend.

Für seitlich liegende oder auf dem Kopf stehende Gesichter ist ein Rotationsensemble mit dem vorhandenen SCRFD der aussichtsreichste erste Versuch: Das Bild wird bei 0, 90, 180 und 270 Grad detektiert, anschließend werden Bounding-Boxes und Landmarken zurücktransformiert und gemeinsam dedupliziert. Diese Variante trifft den beobachteten Fehler direkt, erhält das bestehende Erkennungsmodell und benötigt kein neues Modell oder Framework.

Für echte Out-of-plane-Probleme wie starke Profile oder stark nach oben beziehungsweise unten gedrehte Köpfe reicht ein Rotationsensemble nicht aus. Dafür wären separate Vergleichstests mit pose-robusteren Detektoren nötig. RetinaFace-R50 ist wegen seiner fünf Landmarken der naheliegendste Integrationskandidat, aber die öffentlich genannten Zahlen belegen keinen Vorteil im Immich-typischen 640-Pixel-Single-Pass. Neuere rotationsspezifische Ansätze wie RP-Net oder TCE/RIFD sind wissenschaftlich interessant, derzeit jedoch nicht als reife ONNX-Drop-ins für Immich verfügbar.

## Forschungsfrage

Welche Änderung verbessert in Immich die Erkennung stark gedrehter Gesichter, ohne den bestehenden Recognition-, Embedding- und Clustering-Vertrag unnötig zu verändern?

Die Fragestellung umfasst zwei unterschiedliche Fehlerklassen:

- **Rotation in der Bildebene (Roll/RIP):** Das Gesicht ist im Bild seitlich gedreht oder steht auf dem Kopf.
- **Rotation aus der Bildebene (Yaw/Pitch/ROP):** Das Gesicht erscheint als starkes Profil, schaut deutlich nach oben oder unten oder ist teilweise von der Kamera abgewandt.

Ein falsches EXIF-Orientierungsflag des gesamten Fotos ist davon zu unterscheiden. Immich erzeugt die für die Gesichtserkennung verwendeten Preview-Bilder mit orientierungsabhängiger Sharp-Rotation; gewöhnliche EXIF-Drehungen sollten daher bereits normalisiert sein.

## Aktueller Immich-Vertrag

### Laufzeit und Modellherkunft

Die Python-Abhängigkeit `insightface` ist nicht mehr Bestandteil der ML-Abhängigkeiten. Immich lädt die ONNX-Artefakte selbst und führt sie über ONNX Runtime aus:

- [`machine-learning/pyproject.toml`](../../../machine-learning/pyproject.toml)
- [`machine-learning/immich_ml/models/base.py`](../../../machine-learning/immich_ml/models/base.py)

Die unterstützten Gesichtserkennungsmodelle werden weiterhin als InsightFace-Modelle klassifiziert:

- [`machine-learning/immich_ml/models/constants.py`](../../../machine-learning/immich_ml/models/constants.py)
- [`machine-learning/immich_ml/models/__init__.py`](../../../machine-learning/immich_ml/models/__init__.py)

Der Repository-Standard ist `buffalo_l` mit einem minimalen Detektionsscore von `0.7`:

- [`server/src/config.ts`](../../../server/src/config.ts)

Das offizielle InsightFace-Modellverzeichnis ordnet `buffalo_l` dem Detektor SCRFD-10GF und dem Recognition-Modell ResNet50@WebFace600K zu. Die von Immich bereitgestellten Modellartefakte bleiben entsprechend unter einer InsightFace-Modelllizenz veröffentlicht.

### Detektion

Der Immich-Detektor:

1. dekodiert das Preview-Bild,
2. letterboxt es auf eine feste Größe von 640 × 640,
3. normalisiert es,
4. führt einen ONNX-Inferenzlauf aus,
5. dekodiert SCRFD-Scores, Bounding-Boxes und fünf Landmarken,
6. filtert mit dem konfigurierten Mindestscore und
7. führt Non-Maximum Suppression aus.

Relevante Implementierung:

- [`machine-learning/immich_ml/models/facial_recognition/detection.py`](../../../machine-learning/immich_ml/models/facial_recognition/detection.py)
- [`machine-learning/immich_ml/models/facial_recognition/_ops.py`](../../../machine-learning/immich_ml/models/facial_recognition/_ops.py)

### Alignment und Recognition

Für jedes erfolgreich detektierte Gesicht transformiert Immich die fünf Landmarken mit einer Umeyama-Ähnlichkeitstransformation auf ein ArcFace-Template von 112 × 112 Pixeln. Erst danach erzeugt das Recognition-Modell den Embedding-Vektor:

- [`machine-learning/immich_ml/models/facial_recognition/recognition.py`](../../../machine-learning/immich_ml/models/facial_recognition/recognition.py)
- [`machine-learning/immich_ml/models/facial_recognition/_ops.py`](../../../machine-learning/immich_ml/models/facial_recognition/_ops.py)

Das Alignment kann Rollrotation wirksam korrigieren, sobald ein Gesicht und seine Landmarken gefunden wurden. Es kann jedoch keine vorherige Missed Detection reparieren. Ein Ersatzdetektor ohne kompatible fünf Landmarken ist daher kein Drop-in: Er würde zusätzlich einen Landmark-Detektor oder einen neuen Alignment-Vertrag benötigen.

### Grad der Entkopplung

Die aktuelle Architektur ist in zwei Dimensionen unterschiedlich weit entkoppelt:

| Ebene | Zustand |
| --- | --- |
| Python-Laufzeit | Von `insightface` entkoppelt; Immich besitzt ONNX-Inferenz, Decoding, NMS und Alignment selbst. |
| Interne Klassen | Detektion und Recognition liegen in getrennten Klassen. |
| Konfiguration | Noch gekoppelt; ein gemeinsamer `modelName` wählt das gesamte Modellpaket. |
| Artefakte und Provenienz | Weiterhin InsightFace-/Buffalo-Modellpakete. |
| Recognition-Vertrag | Erfordert Bounding-Box, Score und fünf brauchbare Landmarken. |

Die neue Struktur macht alternative ONNX-Detektoren und Test-Time-Augmentation deutlich einfacher. Eine vollständig unabhängige Auswahl von Detektions- und Recognition-Modell ist aber noch eine eigene Änderung.

## Einordnung von InsightFace und SCRFD

InsightFace ist ein Toolkit und Modellökosystem, kein einzelner Algorithmus. Für die konkrete Frage ist deshalb SCRFD und nicht der Name InsightFace zu bewerten.

Das InsightFace-Projekt ist 2026 weiterhin aktiv. Version 1.0/1.0.1 vereinfachte Installation und lokale Evaluation und entfernte den standardmäßigen C++/Cython-Build. Die Detektionsfamilien bleiben jedoch RetinaFace und SCRFD. In der aktuellen InsightFace-Python-Laufzeit werden dynamische SCRFD-Modelle standardmäßig bei 128 × 128 und 640 × 640 ausgewertet und anschließend gemeinsam dedupliziert. Das ist eine Multi-Scale-Verbesserung, aber kein neuer rotationsinvarianter Detektor.

Die offiziellen SCRFD-Ergebnisse für VGA-/Single-Scale-Inferenz lauten unter anderem:

| Modell | WIDER Easy | WIDER Medium | WIDER Hard | FLOPs | Landmarken |
| --- | ---: | ---: | ---: | ---: | --- |
| SCRFD-10G | 95,16 | 93,87 | 83,05 | 10 G | nein |
| SCRFD-10G-KPS | 95,40 | 94,01 | 82,80 | 10 G | fünf |
| SCRFD-34G | 96,06 | 94,92 | 85,29 | 34 G | nein |

Diese Werte belegen einen weiterhin starken Effizienz-/Genauigkeitskompromiss. Sie belegen aber keine zuverlässige Erkennung bei beliebigen Rollwinkeln. WIDER FACE mischt Skalierung, Verdeckung, Beleuchtung und Pose; eine aggregierte Hard-AP isoliert den Rotationseffekt nicht.

Zusätzlich bleibt trotz der entfernten Python-Abhängigkeit die Lizenz der vortrainierten InsightFace-Modelle relevant: Der InsightFace-Code ist MIT-lizenziert, die bereitgestellten Trainingsdaten und darauf trainierten Modelle sind laut Projektangaben grundsätzlich nur für nichtkommerzielle Forschung freigegeben, sofern keine gesonderte Lizenz besteht. Immich kennzeichnet sein `buffalo_l`-Repository entsprechend mit der InsightFace-Lizenz.

## Ergebnisse aus Immich-Discussions

### Trennung von Detektion und Recognition

[Discussion #26901](https://github.com/immich-app/immich/discussions/26901) fordert ausdrücklich zwei unabhängige Einstellungen:

- Face Detection Model, beispielsweise SCRFD oder RetinaFace
- Face Recognition Model, beispielsweise ResNet50

Als Motivation werden schwierige Bilder genannt, in denen SCRFD für Menschen klar erkennbare Gesichter übersieht. RetinaFace-R50 wird als möglicher Detektor vorgeschlagen. Die Discussion ist am Stichtag offen, hat aber nur einen Community-Kommentar und noch keine Maintainer-Zusage.

### DeepFace als Backend

[Discussion #25851](https://github.com/immich-app/immich/discussions/25851) schlägt DeepFace als abstrakteres Face-Recognition-Backend vor. Der Maintainer sieht keinen konkreten Vorteil im Wechsel des Frameworks und bittet stattdessen um konkrete Modellvorschläge. Er stellt außerdem klar, dass die ML-Laufzeit lediglich Embeddings liefert; Speicherung und Ähnlichkeitssuche befinden sich im Server beziehungsweise in PostgreSQL.

Für das Rotationsproblem ist diese Ablehnung nachvollziehbar: DeepFace ist primär eine Integrationsschicht. Ohne einen nachweislich besseren Detektor ändert das Framework allein weder Rotationserkennung noch Landmarkenqualität.

### Manuelle Behandlung übersehener Gesichter

[Discussion #7301](https://github.com/immich-app/immich/discussions/7301) enthält mehrere relevante Beobachtungen:

- Ein Nutzer konnte trotz Absenkung des Mindestscore auf `0.3` nicht alle Gesichter detektieren und erhielt erwartungsgemäß mehr False Positives.
- Ein Maintainer weist darauf hin, dass Recognition ohne Landmarken-Alignment stark abweichende Embeddings erzeugt. Eine manuell gezeichnete Bounding-Box ist deshalb kein Ersatz für eine qualifizierte Detektion mit Landmarken.
- Als Community-Idee wurde vorgeschlagen, einen vom Nutzer markierten Bildbereich mit empfindlicheren Einstellungen erneut zu scannen.
- Eine weitere Idee ist ein gezielter Rescan einzelner Bilder statt der gesamten Bibliothek.

Die manuelle Gesichtszuteilung und das Löschen erkannter Gesichter wurden mit [PR #16062](https://github.com/immich-app/immich/pull/16062) umgesetzt. Das ist ein brauchbarer Korrekturpfad für den Nutzer, erzeugt aber keine neuen Landmarken und verbessert den automatischen Detektor nicht.

[Discussion #14629](https://github.com/immich-app/immich/discussions/14629) nennt ausdrücklich schlechte Bildqualität und ungewöhnliche Gesichtsdrehungen als Situationen, in denen die automatische Detektion versagt. Sie wurde als Duplikat des manuellen Tagging-Themas geschlossen.

### InspireFace

[Discussion #24392](https://github.com/immich-app/immich/discussions/24392) schlägt InspireFace als moderneren Nachfolger vor. Der verantwortliche ML-Maintainer bewertet Modellidentität und Qualität als zu intransparent: Es fehlten öffentliche Evaluationsergebnisse, Trainingscode und ein klar dokumentiertes Modellformat. InspireFace ist damit ohne zusätzliche Evidenz kein qualifizierbarer Kandidat.

### Korrektur des RetinaFace-Vergleichs

In den Discussions werden folgende Werte gegenübergestellt:

- RetinaFace-R50: 96,5 / 95,6 / 90,4 WIDER Easy/Medium/Hard
- SCRFD-10G: 95,16 / 93,87 / 83,05

Dieser Vergleich ist nicht belastbar. Das RetinaFace-Paper erzeugt die hohen Werte mit horizontalem Flip, fünf Bildskalen mit kurzen Kanten von 500, 800, 1100, 1400 und 1700 Pixeln sowie anschließendem Box-Voting. Die SCRFD-Zahl stammt aus einem einzelnen VGA-Lauf. In der offiziellen SCRFD-Tabelle unter einheitlicher VGA-Bedingung liegt RetinaFace-R50 bei 94,92 / 91,90 / 64,17 und SCRFD-10G bei 95,16 / 93,87 / 83,05.

Daraus folgt nicht, dass RetinaFace generell schlechter ist. Es folgt lediglich, dass die in der Discussion genannten Zahlen keinen RetinaFace-Vorteil im Immich-typischen 640-Pixel-Single-Pass belegen. Auch eine Überlegenheit bei starkem Roll lässt sich daraus nicht ableiten.

## Kandidatenbewertung

### 1. SCRFD mit Rotationsensemble

**Prinzip:** Das bestehende Bild wird bei 0, 90, 180 und 270 Grad durch denselben Detektor geschickt. Bounding-Boxes und Landmarken werden anschließend in die Originalkoordinaten zurücktransformiert und mit einem gemeinsamen NMS dedupliziert.

**Evidenz:** Das rotationsspezifische PCN-Paper evaluierte genau dieses Vierfachverfahren als „divide and conquer“-Baseline. Es reduziert jeden beliebigen Rollwinkel auf einen Bereich, den ein auf aufrechte Gesichter trainierter Detektor eher beherrscht.

**Vorteile:**

- adressiert direkt In-plane-Rotation,
- behält das bekannte SCRFD-Modell,
- behält fünf Landmarken und das bestehende ArcFace-Alignment,
- keine neue Modell- oder Trainingsdatenlizenz,
- keine Änderung an Embeddings, Clustering oder bestehenden Personen,
- mit der neuen Immich-eigenen Detektorklasse überschaubar integrierbar.

**Nachteile:**

- im Worst Case etwa vierfache Detektorarbeit,
- potenziell zusätzliche False Positives,
- benötigt korrekte Rücktransformation aller Boxen und Landmarken sowie globale Deduplizierung,
- hilft nicht gegen starke 3D-Profile.

**Bewertung:** Bester erster Experimentschritt für seitlich liegende oder kopfstehende Gesichter.

Ein Retry nur dann, wenn der erste Lauf gar kein Gesicht findet, spart Rechenzeit, übersieht aber weiterhin gedrehte Gesichter in Bildern, die zusätzlich mindestens ein aufrechtes Gesicht enthalten. Für vollständige Recall-Verbesserung ist deshalb ein echtes Ensemble oder ein verlässlicherer Trigger nötig.

### 2. Threshold-Absenkung

Der Immich-Standard `0.7` ist präzisionsorientiert; Upstream-SCRFD verwendet standardmäßig `0.5`. Eine Absenkung auf `0.5` kann gedrehte Gesichter retten, die zwar erkannt, aber niedrig bewertet wurden.

Sie löst keine Fälle, in denen SCRFD überhaupt keinen geeigneten Kandidaten erzeugt. Die Community-Erfahrung mit `0.3` zeigt außerdem den erwarteten Anstieg von False Positives. Die offizielle Immich-Dokumentation empfiehlt, nicht unter `0.5` zu gehen.

**Bewertung:** Günstige Kontrollvariante im Benchmark, aber keine alleinige Lösung.

### 3. RetinaFace-R50

RetinaFace ist ein bewährter InsightFace-Detektor mit fünf Landmarken und damit konzeptionell näher am aktuellen Vertrag als viele generische Objektdetektoren. Das Modell ist allerdings älter und deutlich schwerer. Die häufig zitierten hohen WIDER-Werte beruhen auf aufwendiger Multi-Scale-/Flip-Auswertung und belegen weder bessere Single-Pass-Leistung noch Rotationsrobustheit.

**Bewertung:** Sinnvoller Vergleichskandidat, insbesondere wenn das Problem starke Yaw-/Pitch-Posen statt Roll betrifft. Kein bereits belegtes Upgrade.

### 4. YOLO5Face und YOLO-FaceV2

YOLO5Face ergänzt YOLOv5 um einen Fünf-Landmarken-Head und erreicht starke WIDER-FACE-Ergebnisse. YOLO-FaceV2 konzentriert sich zusätzlich auf kleine und verdeckte Gesichter. Beide Arbeiten optimieren jedoch primär allgemeine WIDER-Leistung, nicht explizit beliebige Rollwinkel.

Für Immich wären ein neuer Decoder, Modellbereitstellung, Landmarkenvalidierung und eine Lizenzprüfung erforderlich. Das offizielle YOLO5Face-Repository steht unter GPL-3.0; die Herkunft und Nutzungsbedingungen der konkreten vortrainierten Gewichte müssen zusätzlich geprüft werden.

**Bewertung:** Sekundäre Vergleichskandidaten für allgemeine schwierige Aufnahmen, nicht erste Wahl für ein isoliertes Rollproblem.

### 5. DamoFD und EfficientFace

DamoFD und EfficientFace berichten Verbesserungen auf WIDER FACE beziehungsweise bessere Effizienz. DamoFD existiert als ModelScope-/PyTorch-Pipeline; eine Community-Variante ergänzt Landmarken. Ein direkter, sauber lizenzierter ONNX-Vertrag mit fünf Landmarken für Immich ist nicht belegt. Auch hier fehlt spezifische Evidenz für beliebige Rollrotation.

**Bewertung:** Literaturbeobachtung, derzeit kein bevorzugter Integrationskandidat.

### 6. YuNet

YuNet ist ein kleiner, schneller, MIT-lizenzierter ONNX-Detektor mit Landmarken. Das OpenCV Zoo liefert aktuelle Artefakte einschließlich dynamischer Eingabeform. Seine WIDER-FACE-Werte liegen jedoch deutlich unter SCRFD-10G-KPS.

**Bewertung:** Gute Option für minimale Ressourcen, aber kein plausibles Qualitätsupgrade für schwierige gedrehte Gesichter.

### 7. PCN

Progressive Calibration Networks wurden speziell für vollständige 360-Grad-Rollrotation entwickelt und auf Multi-Oriented FDDB sowie einem rotierten WIDER-Subset getestet. PCN kalibriert die Orientierung schrittweise auf einen aufrechten Bereich.

Die Architektur stammt aus 2018, verwendet einen eigenen mehrstufigen Vertrag und ist kein kompatibler moderner ONNX-/Fünf-Landmarken-Drop-in.

**Bewertung:** Starke methodische Evidenz für Rotation und für das Vierfach-Rotationsverfahren, aber nicht das bevorzugte Produktionsmodell.

### 8. RP-Net

RP-Net, veröffentlicht 2025, transformiert Rotationen in den Polarkoordinatenraum und kombiniert Detektion mit Landmarkenlokalisierung. Das Paper adressiert vollständige 360-Grad-Rotation explizit.

Bei der Recherche wurde kein ausreichend dokumentiertes offizielles ONNX-Artefakt mit klarer Lizenz und einem direkt nutzbaren Immich-Vertrag gefunden.

**Bewertung:** Wissenschaftlich interessanter Kandidat, aktuell nicht produktionsreif für Immich.

### 9. TCE/RIFD

„Topology-Guided Semantic Face Center Estimation for Rotation-Invariant Face Detection“ wurde 2026 in IEEE Transactions on Image Processing veröffentlicht. Der Ansatz adressiert sowohl In-plane- als auch Out-of-plane-Rotation, verwendet topologische Landmarkenbeziehungen, einen Hybrid-ViT und einen neuen rotationsbewussten Datensatz.

Das öffentliche Repository bestand am Stichtag aus sechs Commits, enthielt keine ausführbare Modellgewichtedatei im vorgesehenen `weights`-Verzeichnis, kein eigenes Top-Level-Lizenzfile und kein ONNX-Artefakt. Das Verfahren ist daher nicht reproduzierbar genug für eine Immich-Qualifikation.

**Bewertung:** Aktuell der fachlich interessanteste Forschungsansatz für kombinierte Roll- und Profilprobleme, aber noch kein verwendbarer Kandidat.

### 10. img2pose

img2pose erkennt Gesichter indirekt über eine direkte 6DoF-Posenschätzung und ist damit für starke Yaw-, Pitch- und Rollwinkel interessant. Es basiert auf Faster R-CNN/PyTorch und liefert Pose sowie Bounding-Boxes statt des bestehenden Immich-Vertrags mit fünf Landmarken.

**Bewertung:** Relevanter Referenzkandidat für extreme Out-of-plane-Posen, aber ein größerer Architekturwechsel und kein Drop-in.

## Empfohlener Qualifikationsversuch

Vor einer Implementierung oder Produktionsänderung sollte ein kleiner, reproduzierbarer lokaler Datensatz erstellt werden. Er muss tatsächliche Problemfotos aus der Bibliothek enthalten und darf nicht nur aus öffentlichen WIDER-Beispielen bestehen.

### Datensatz

Empfohlener Umfang: 30 bis 100 Problemfotos plus eine ähnlich große Kontrollmenge.

Die Gesichter sollten mindestens in folgende Gruppen annotiert werden:

- aufrecht beziehungsweise geringe Rotation,
- Roll 30 bis 60 Grad,
- Roll 60 bis 120 Grad,
- kopfstehend beziehungsweise Roll über 120 Grad,
- starkes Profil/Yaw,
- starkes Pitch,
- klein oder teilweise verdeckt,
- gemischte Bilder mit aufrechten und gedrehten Gesichtern.

### Kandidaten

1. Bestehendes SCRFD bei `minScore = 0.7`
2. Bestehendes SCRFD bei `minScore = 0.5`
3. SCRFD bei 0/90/180/270 Grad und anschließendem globalen NMS
4. Optional RetinaFace-R50 unter derselben Eingabeauflösung und demselben Score-/NMS-Vertrag

Weitere Modelle sollten erst aufgenommen werden, wenn diese kurze Serie die Frage nicht entscheidet.

### Messgrößen

- Recall der annotierten Gesichter insgesamt und pro Rotationsgruppe
- False Positives pro Bild
- Anteil der Detektionen mit plausiblen fünf Landmarken
- Anteil der Detektionen, aus denen erfolgreich ein Embedding erzeugt wird
- Identitätsstabilität der erzeugten Embeddings gegenüber einem aufrechten Referenzbild
- Detektorzeit pro Bild
- gesamte ML-Zeit pro Bild
- maximaler GPU-Speicherbedarf
- Anzahl doppelter Detektionen vor und nach globalem NMS

### Entscheidungstore

Ein Kandidat ist erst qualifiziert, wenn er:

- den Recall auf den realen Problemfotos deutlich verbessert,
- die Kontrollmenge nicht relevant verschlechtert,
- keine unvertretbare False-Positive-Zunahme erzeugt,
- gültige Landmarken für das bestehende Alignment liefert,
- auf der DGX-Spark-Laufzeit reproduzierbar funktioniert und
- eine geklärte Modell- und Gewichts-Lizenz besitzt.

Keiner der untersuchten Ersatzdetektoren erfüllt diese Bedingungen allein aufgrund der öffentlichen Literatur. Der Forschungsstand unterstützt daher einen Rotationsensemble-Benchmark als nächsten Schritt, aber noch keine Produktionsadoption.

## Empfohlene technische Richtung

Falls der Benchmark die Roll-Hypothese bestätigt, ist die kleinste sinnvolle Änderung:

1. Die bestehende SCRFD-Vorverarbeitung und ONNX-Session wiederverwenden.
2. Vier orthogonale Bildorientierungen auswerten.
3. Für jede Orientierung Boxen und fünf Landmarken mathematisch korrekt zurücktransformieren.
4. Alle Kandidaten gemeinsam nach Score filtern und per NMS deduplizieren.
5. Erst die deduplizierten Gesichter an das bestehende Alignment und Recognition-Modell übergeben.
6. Verhalten zunächst lokal und optional halten; keine automatische Neubearbeitung der Bibliothek.

Eine separate Konfiguration von Detektions- und Recognition-Modell ist langfristig sinnvoll, muss für diesen ersten Versuch aber nicht zwingend vorgezogen werden. Das Rotationsensemble kann den vorhandenen `buffalo_l`-Vertrag nutzen und vermeidet damit eine breitere Konfigurations-, UI- und Migrationsänderung.

## Quellen

### Primärquellen zu Modellen und Benchmarks

- InsightFace-Projekt und Lizenz: <https://github.com/deepinsight/insightface>
- InsightFace Python Library und Modellverzeichnis: <https://github.com/deepinsight/insightface/blob/master/python-package/README.md>
- SCRFD-Code, Ergebnisse und ONNX-Konvertierung: <https://github.com/deepinsight/insightface/tree/master/detection/scrfd>
- SCRFD-Paper, ICLR 2022: <https://arxiv.org/abs/2105.04714>
- Immich-`buffalo_l`-Artefakte: <https://huggingface.co/immich-app/buffalo_l/tree/main/detection>
- WIDER FACE: <https://arxiv.org/abs/1511.06523>
- RetinaFace-Paper: <https://arxiv.org/abs/1905.00641>
- RetinaFace-Implementierung und Modellangaben: <https://github.com/deepinsight/insightface/blob/master/detection/retinaface/README.md>
- YOLO5Face-Paper: <https://arxiv.org/abs/2105.12931>
- YOLO5Face-Repository: <https://github.com/deepcam-cn/yolov5-face>
- YOLO-FaceV2-Paper: <https://arxiv.org/abs/2208.02019>
- YOLO-FaceV2-Repository: <https://github.com/Krasjet-Yu/YOLO-FaceV2>
- DamoFD-Implementierung: <https://github.com/ly19965/EasyFace/tree/master/face_project/face_detection/DamoFD>
- EfficientFace-Paper: <https://arxiv.org/abs/2302.11816>
- OpenCV YuNet: <https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/README.md>
- PCN-Paper: <https://arxiv.org/abs/1804.06039>
- RP-Net-Paper: <https://www.sciencedirect.com/science/article/pii/S0031320324007957>
- TCE/RIFD-Publikation: <https://pubmed.ncbi.nlm.nih.gov/41576111/>
- TCE/RIFD-Code: <https://github.com/Catster111/TCE_RIFD>
- img2pose-Paper: <https://openaccess.thecvf.com/content/CVPR2021/html/Albiero_img2pose_Face_Alignment_and_Detection_via_6DoF_Face_Pose_Estimation_CVPR_2021_paper.html>

### Immich-Discussions und Änderungen

- Trennung von Detektion und Recognition: <https://github.com/immich-app/immich/discussions/26901>
- Alternative Backends und konkrete Modellwahl: <https://github.com/immich-app/immich/discussions/25851>
- Manuelle Behandlung nicht detektierter Gesichter: <https://github.com/immich-app/immich/discussions/7301>
- Ungewöhnliche Gesichtsdrehung als Fehlerfall: <https://github.com/immich-app/immich/discussions/14629>
- Erklärung der Immich-Gesichtspipeline: <https://github.com/immich-app/immich/discussions/8347>
- InspireFace-Bewertung: <https://github.com/immich-app/immich/discussions/24392>
- Implementierung manueller Gesichtszuteilung: <https://github.com/immich-app/immich/pull/16062>

## Abgrenzung

Dieser Bericht autorisiert keine Änderung am Immich-Code, keine Bereitstellung eines neuen Modells, keine Neuberechnung bestehender Face-Daten und keine Produktionsänderung. Eine Adoption erfordert einen getrennt freigegebenen Implementierungs- und Qualifikationsschritt.
