# DGX-Spark-Design: Rotationsrobuste Gesichtserkennung

**Stand:** 11. August 2026

**Status:** Freigegebenes Design; keine Implementierungs- oder Rolloutfreigabe

## Ziel

Das DGX-Spark-Machine-Learning-Image soll Gesichter zuverlässiger erkennen, die im Bild seitlich liegen oder auf dem Kopf stehen. Dafür wird der bestehende SCRFD-Detektor mit `antelopev2` auf vier orthogonalen Bildorientierungen ausgeführt: 0, 90, 180 und 270 Grad.

Die Änderung muss zwei Ziele gleichzeitig erfüllen:

1. Bei bestehenden Immich-Gesichtern bleibt die bisherige 0-Grad-Bounding-Box stabil, damit Immich sie beim späteren **Refresh** weiterhin demselben Face-Datensatz zuordnet.
2. Für Recognition und neue Bilder dürfen die Landmarken aus der am besten bewerteten Orientierung stammen, damit ein grenzwertiger 0-Grad-Treffer nicht die bessere Ausrichtung eines 90-, 180- oder 270-Grad-Laufs verdrängt.

Die Qualifikation beginnt ohne Änderung der Immich-Datenbank. Ein vollständiger Refresh der rund 68.000 Bestandsbilder ist ein nachgelagerter, separat freizugebender Betriebsschritt.

## Ausgangslage

Immich verwendet für `antelopev2` und `buffalo_l` dieselbe SCRFD-10GF-KPS-Detektordatei. Für das hier untersuchte Problem ist daher `antelopev2` gegenüber `buffalo_l` kein abweichender Detektorkandidat. Das Recognition-Modell bleibt `antelopev2`.

Zum Stand dieses Designs haben die von Immich veröffentlichten `antelopev2`-Artefakte folgende Identität:

| Artefakt | Größe | SHA-256 |
| --- | ---: | --- |
| Detection `model.onnx` | 16.923.827 Byte | `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91` |
| Recognition `model.onnx` | 260.665.334 Byte | `4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf` |

Vor einer Qualifikation müssen Repository-Revision, Kandidatenimage-Digest, Plattform, Modellartefakte und Laufzeitkonfiguration erneut aus der tatsächlich verwendeten Umgebung erfasst werden. Ein Cache-Verzeichnis oder Modellname allein gilt nicht als Identitätsnachweis.

Der aktuelle Ablauf ist:

1. Immich letterboxt das Preview auf 640 × 640 Pixel.
2. SCRFD liefert Scores, Bounding-Boxes und fünf Landmarken.
3. Die fünf Landmarken werden per Umeyama-Transformation auf das ArcFace-Template mit 112 × 112 Pixeln ausgerichtet.
4. `antelopev2` erzeugt aus diesem ausgerichteten Ausschnitt ein Embedding.

Recognition erhält den ursprünglichen Bildwinkel nicht. Seine Qualität hängt daher wesentlich davon ab, wie zuverlässig die ausgewählten Landmarken den Gesichtsausschnitt ausrichten.

Beim bestehenden Face-Detection-**Refresh** führt Immich für alle Assets eine neue Detection aus. Ein vorhandenes Gesicht wird bei einer Überschneidung von mehr als `0,5` IoU wiedererkannt. Sein vorhandenes ML-Embedding wird dabei nicht ersetzt. Neu entdeckte Gesichter erhalten dagegen unmittelbar ein neues Embedding und werden anschließend in die bestehende Facial-Recognition-Queue gestellt.

## Scope

### In Scope

- Eine optionale rotationsbasierte SCRFD-Auswertung in der bestehenden ML-Face-Detection.
- Verlustfreie Bildrotationen um 0, 90, 180 und 270 Grad.
- Exakte Rücktransformation von Bounding-Boxes und Landmarken in die Originalkoordinaten.
- Konservative, deterministische Zuordnung und Deduplizierung der Orientierungsergebnisse.
- Eine DGX-Spark-spezifische Aktivierung.
- Fokussierte Unit-Tests, ein datenbankfreier Bildtest und ein gestufter Live-Canary.
- Ein späterer vollständiger Face-Detection-Refresh über den bestehenden Immich-Jobmechanismus.

### Out of Scope

- Änderungen am Immich-Server, an der Weboberfläche, API oder Datenbankstruktur.
- Ein neues Face-Detection- oder Recognition-Modell.
- Eine getrennte Modellwahl für Detection und Recognition.
- Zusätzliche Winkel oder frei konfigurierbare Winkelmengen.
- Out-of-plane-Optimierungen für starke Yaw- oder Pitch-Posen.
- Eine erneute Recognition bereits bestehender, erfolgreich zugeordneter ML-Gesichter.
- Ein Facial-Recognition-**Reset** oder das Löschen vorhandener Personen.
- Ein separates Immich-Testsystem.
- Ein Snapshot des `profile`-Verzeichnisses oder ein automatisch ausgeführter Restore.
- Änderungen an offiziellen Standardimages.

## Aktivierung

Die ML-Konfiguration erhält genau eine neue boolesche Einstellung:

```text
MACHINE_LEARNING_FACE_ROTATIONS=true
```

Das interne Feld heißt `face_rotations` und ist standardmäßig `false`.

Nur `Dockerfile.dgx-spark` aktiviert die Einstellung. Alle anderen Images und lokale Standardkonfigurationen behalten den bisherigen einzelnen 0-Grad-Lauf. Eine explizite Umgebungsvariable des Deployments darf den im DGX-Image gesetzten Wert mit `false` überschreiben, damit das Verhalten ohne Neubau des Images für nachfolgende Requests deaktiviert werden kann.

Die Einstellung beeinflusst ausschließlich Face Detection. Modellname, `minScore`, Recognition, Embedding-Dimension, Serverrequest und Serverresponse bleiben unverändert.

## Detektionsablauf

### Deaktivierter Pfad

Bei `face_rotations=false` bleibt der heutige Ablauf strukturell unverändert:

- einmaliges Dekodieren,
- ein Letterbox- und Normalisierungsschritt,
- genau ein ONNX-Inferenzlauf,
- bestehendes Decoding, Score-Filtering und NMS sowie
- unveränderte Rückgabe von Boxen, Scores und Landmarken.

Tests müssen beweisen, dass dieser Pfad dieselben Ausgaben wie vor der Änderung liefert und keine zusätzlichen Sessionaufrufe ausführt.

### Aktivierter Pfad

Bei `face_rotations=true` wird das Bild einmal dekodiert. Daraus entstehen vier verlustfreie Orientierungen ohne interpolierende Bildtransformation. Jede Orientierung durchläuft mit derselben geladenen ONNX-Session:

1. die bestehende Letterbox auf 640 × 640,
2. die bestehende Normalisierung,
3. einen separaten SCRFD-Inferenzlauf,
4. dasselbe `minScore`-Filtering und
5. dieselbe orientierungsinterne NMS.

Die vier Läufe unterscheiden sich ausschließlich in der orthogonalen Bildorientierung. Modell, Session, Provider und Requestparameter bleiben identisch.

## Koordinatenrückführung

Alle Boxecken und alle fünf Landmarken werden nach der Skalierungsrückführung aus der jeweiligen Orientierung in das Koordinatensystem des dekodierten Originalbilds transformiert. Die Transformation verwendet die ursprüngliche Bildbreite und -höhe und muss für Hoch- und Querformat algebraisch invertierbar sein.

Für die mit `np.rot90` gegen den Uhrzeigersinn erzeugten Orientierungen gelten bei ursprünglicher Breite `W` und Höhe `H` folgende Rücktransformationen von `(x', y')` nach `(x, y)`:

- `0°`: `(x, y) = (x', y')`
- `90°`: `(x, y) = (W - 1 - y', x')`
- `180°`: `(x, y) = (W - 1 - x', H - 1 - y')`
- `270°`: `(x, y) = (y', H - 1 - x')`

Diese Formeln gelten für Landmarken als Pixelmittelpunkte. Bounding-Boxes verwenden dagegen kontinuierliche Kantenkoordinaten. Für `[links, oben, rechts, unten] = [l, t, r, b]` gelten deshalb ohne `-1`:

- `0°`: `[l, t, r, b]`
- `90°`: `[W - b, l, W - t, r]`
- `180°`: `[W - r, H - b, W - l, H - t]`
- `270°`: `[t, H - r, b, H - l]`

Landmarken und Boxen werden bewusst nicht durch denselben Koordinatenhelfer transformiert, damit kein systematischer Ein-Pixel-Versatz entsteht.

Die Implementierung darf Landmarkenreihenfolge und Links-/Rechts-Semantik nicht vertauschen. Sie führt keine Spiegelung aus. Nicht endliche Koordinaten sind ein Requestfehler. Für normale, vom bestehenden SCRFD-Decoder gelieferte Randkoordinaten wird kein neuer, strengerer Clipping- oder Ablehnungsvertrag eingeführt.

Exakte synthetische Tests prüfen für alle vier Orientierungen:

- einzelne Punkte,
- fünf geordnete Landmarken,
- rechteckige Bounding-Boxes,
- Hoch- und Querformat,
- Vorwärts- plus Rücktransformation sowie
- unveränderte 0-Grad-Geometrie.

## Konservative Zuordnung

Die bereits orientierungsintern deduplizierten Ergebnisse werden in Originalkoordinaten zusammengeführt. Der 0-Grad-Lauf ist die Bestandsreferenz.

### Sichere Zuordnung

Ein gedrehter Treffer darf einem 0-Grad-Treffer nur zugeordnet werden, wenn ihre Bounding-Boxes mehr als `0,5` IoU erreichen. Das entspricht der Grenze, mit der der aktuelle Immich-Server beim Refresh ein vorhandenes Gesicht wiedererkennt.

Die Zuordnung ist deterministisch. Jeder gedrehte Treffer wird höchstens einer 0-Grad-Box zugeordnet; einer 0-Grad-Box dürfen dagegen passende Treffer aus mehreren Orientierungen angehören. Kandidatenpaare werden nach absteigendem IoU, anschließend nach Score und zuletzt nach einer festen Winkelreihenfolge verarbeitet.

Die Beziehung ist damit ausdrücklich eine 0-Grad-verankerte n:1-Gruppierung und keine 1:1-Paarung. Beispielsweise dürfen die Treffer `A@90`, `A@180` und `A@270` gemeinsam der Box `A@0` zugeordnet werden. Überlappt ein einzelner gedrehter Treffer mehrere 0-Grad-Boxen mit mehr als `0,5` IoU, wird er ausschließlich der Box mit dem höchsten IoU zugeordnet. Bei gleichem IoU entscheiden der feste Score-/Winkel-/Index-Tiebreak. Alle 0-Grad-Boxen bleiben unabhängig von dieser Entscheidung erhalten; eine nicht ausgewählte Box verwendet weiterhin ihre eigenen 0-Grad-Landmarken.

Für jede sicher zugeordnete Gruppe gilt:

- Die zurückgegebene Bounding-Box ist byte- beziehungsweise wertgleich zur 0-Grad-Box.
- Score und Landmarken stammen aus dem Gruppenmitglied mit dem höchsten SCRFD-Score.
- Bei exakt gleichem Score gewinnt zunächst die Orientierung mit der geringeren absoluten Restneigung der Augenlinie im jeweiligen Detektoreingabebild und danach die feste Winkelreihenfolge.
- Recognition richtet das Originalbild anhand der ausgewählten, bereits zurücktransformierten Landmarken aus.

Damit bleibt die für den Server sichtbare Bestandsgeometrie stabil, während neue Bilder und neu entdeckte Gesichter von besser bewerteten Landmarken profitieren können.

### Unklare Zuordnung

Erreichen zwei Boxen nicht mehr als `0,5` IoU, liegen ihre Mittelpunkte aber jeweils innerhalb der anderen Box, gilt die Zuordnung als unklar. In diesem Fall:

- bleibt ausschließlich der 0-Grad-Treffer erhalten,
- werden keine gedrehten Landmarken übernommen und
- wird der gedrehte Treffer nicht als zusätzliches Gesicht ausgegeben.

Der erste Produktionsversuch priorisiert damit das Vermeiden falscher Landmark-Zuordnungen und doppelter Gesichter gegenüber maximalem Recall in geometrisch mehrdeutigen Fällen.

### Unabhängige gedrehte Treffer

Ein gedrehter Treffer darf nur dann als neues Gesicht weiterverarbeitet werden, wenn keine sichere oder unklare Beziehung zu einer 0-Grad-Box besteht. Die verbleibenden Treffer aus 90, 180 und 270 Grad werden orientierungsübergreifend mit der bestehenden NMS-Schwelle dedupliziert. Pro Gruppe gewinnt der höchste Score; Gleichstände folgen der festen Winkelreihenfolge.

Der Gewinner liefert Box, Score und Landmarken. Diese neuen Treffer werden vom unveränderten Server als neue Gesichter gespeichert und automatisch an Facial Recognition weitergereicht.

## Fehlerverhalten

Der Rotationsmodus ist ein einheitlicher Kandidat und kein Best-Effort-Zusatz. Schlägt Dekodierung, einer der vier Inferenzläufe, Koordinatenrückführung oder Ergebnisvalidierung fehl, schlägt der gesamte ML-Request über den bestehenden Fehlerpfad fehl. Es gibt keinen stillen Rückfall auf nur 0 Grad.

Der Operator kann bei systematischen Problemen die Face-Detection-Queue pausieren und `MACHINE_LEARNING_FACE_ROTATIONS=false` setzen. Das deaktiviert die Änderung für folgende Requests, verändert aber keine bereits gespeicherten Face-Datensätze.

## Tests

### Automatisierte Tests

Die fokussierten Tests müssen mindestens beweisen:

- Die neue Einstellung ist ohne Umgebungsvariable `false` und akzeptiert die booleschen Umgebungswerte des bestehenden Settings-Systems.
- Nur das DGX-Spark-Dockerfile aktiviert die Einstellung.
- Der deaktivierte Pfad ruft die ONNX-Session genau einmal auf und behält seine bisherigen Ausgaben.
- Der aktivierte Pfad verwendet dieselbe Session genau viermal.
- Alle Koordinatentransformationen und ihre Inversen sind für Hoch- und Querformat korrekt.
- Eine sichere Zuordnung behält exakt die 0-Grad-Box und übernimmt Score und Landmarken des besten Winkels.
- Die 0-Grad-verankerte n:1-Zuordnung ist bei mehreren nahen Gesichtern deterministisch: Ein gedrehter Treffer gehört höchstens zu einer Baseline, eine Baseline darf aber Treffer aus mehreren Winkeln sammeln.
- Eine unklare Zuordnung behält ausschließlich den 0-Grad-Treffer.
- Ein unabhängiger gedrehter Treffer wird ausgegeben und Duplikate über Winkel hinweg werden entfernt.
- Nicht endliche transformierte Koordinaten lassen den Request fehlschlagen.
- `minScore`, bestehende NMS-Schwelle und Recognition-Aufrufvertrag bleiben unverändert.

Die relevanten vorhandenen ML-Tests sowie Format-, Typ- und Lockfile-Prüfungen des DGX-Spark-Images müssen ebenfalls bestehen. Repository-fremde CI ist kein Akzeptanzkriterium; die Spec verlangt reproduzierbare, von diesem Repository beziehungsweise dem Kandidatenlauf selbst erzeugte Evidenz.

### Geschützter datenbankfreier Bildtest

Vor einem Produktivrollout wird der Kandidat direkt gegen geschützte Bildkopien ausgeführt. Das benötigt keine zweite Immich-Installation und verändert keine Immich-Datenbank.

Der minimale Korpus besteht aus:

- 10 privaten, aufrechten Ausgangsbildern mit bekannten Gesichtern und
- 10 Bildern ohne erwartetes Gesicht als Negativkontrolle.

Die privaten Dateien bleiben außerhalb des Repositorys in einem nur für den ausführenden Benutzer lesbaren Verzeichnis. Repository-sicher sind ausschließlich Dateihashes, aggregierte Metriken, Kandidatenidentitäten und die Gate-Entscheidung.

Die Provenienzprüfung bleibt verhältnismäßig: Vor und nach der Messung werden die Mitgliedschaft und der Inhalt des gewöhnlich verwendeten Korpus sowie die normalerweise geladenen Modelldateien verglichen. Nicht erforderlich sind adversariale Same-User-Swap-/Restore-Garantien, Symlink-/Inode-Garantien, Garantien gegen Concurrent Writer oder benutzerdefinierte byte-backed-Session-Garantien.

Die positiven Ausgangsbilder werden mit fest dokumentierter Rotationsinterpolation, Randbehandlung und Kodierung in 0, 30, 45, 60, 90, 135, 180 und 270 Grad erzeugt. Die Negativkontrolle wird bei 0, 90, 180 und 270 Grad ausgewertet. Baseline und Kandidat verwenden dieselben Dateien, dieselbe Reihenfolge, dasselbe `antelopev2`, denselben `minScore`, dieselbe Runtime und denselben Provider. Das einzige beabsichtigte Delta ist `face_rotations`.

## Qualifikationsgates

### Harte Kandidatengates

Der Kandidat ist nur qualifiziert, wenn:

- alle automatisierten Tests bestehen,
- Modell-, Image-, Runtime- und Konfigurationsidentität vollständig erfasst sind,
- der deaktivierte Pfad die Baseline reproduziert,
- jede Baseline-Box im aktivierten Ergebnis als exakt erhaltene 0-Grad-Box vertreten ist,
- der Recall in keiner Winkelgruppe unter der Baseline liegt und über alle Nichtnullwinkel mindestens einen zusätzlichen erwarteten Treffer liefert,
- die Negativkontrolle nicht mehr False Positives als die Baseline erzeugt,
- jeder ausschließlich durch Rotation gefundene positive Treffer ein Embedding innerhalb des live konfigurierten `maxDistance` zur aufrechten Referenz erzeugt,
- der mediane Embedding-Abstand gemeinsamer Treffer zur aufrechten Referenz in keiner Winkelgruppe schlechter als bei der Baseline ist,
- kein Requestfehler, OOM oder Containerneustart auftritt und
- `cuda_used` nur dann `true` ist, wenn beide geladenen ONNX-Runtime-Sessions nach Abschluss der vollständigen Messschleife `CUDAExecutionProvider` an erster Stelle melden und der aktuelle Qualifikationsprozess positive GPU-Speicherbelegung hat. Die normale ONNX-Runtime-CPU-Fallback-Kette von Immich bleibt erlaubt; ein abschließender CPU-Providerzustand ist ein gültiger, aber nicht berechtigender Kandidatenlauf (`ineligible`), keine ungültige Messung.

Ein Fehler in einem harten Gate macht den eingefrorenen Kandidaten für den Produktiv-Canary ungeeignet. Einzelne fehlende Performancekollektoren dürfen ausschließlich ihre jeweilige Metrik ungültig machen, nicht nachträglich Qualitätsgates relativieren.

### Vergleichsmetriken

Zusätzlich werden dokumentiert:

- Recall pro Winkel,
- False Positives pro Negativbild,
- Auswahlhäufigkeit pro Orientierung,
- Anzahl sicherer, unklarer und unabhängiger Zuordnungen,
- Cosine-Distance zur aufrechten Referenz,
- Detektor- und Gesamtzeit pro Bild,
- Durchsatz,
- maximaler GPU- beziehungsweise Unified-Memory-Verbrauch sowie
- aus dem gemessenen Durchsatz abgeleitete Dauer für rund 68.000 Assets.

Die Hochrechnung ist eine Entscheidungshilfe für das Wartungsfenster und kein Beleg für einen tatsächlich abgeschlossenen Bestandslauf.

## Gestufter Produktiv-Canary

Ein bestandener datenbankfreier Bildtest erlaubt nur den Canary, nicht den vollständigen Refresh.

### Vorbereitung

Unmittelbar vor jeder Produktionsänderung werden frisch erfasst:

- aktueller Git-Stand,
- aktuelles ML-Image mit unveränderlichem Digest,
- Portainer-Stack-ID und tatsächlich laufende Containeridentität,
- relevante Umgebungsvariablen ohne Geheimniswerte,
- `antelopev2`-Artefakthashes,
- Face-Detection- und Facial-Recognition-Queue-Zustand,
- ML-Containerzustand, Restart-Zähler und CUDA-Verfügbarkeit sowie
- aggregierte Anzahl von Assets, ML-Gesichtern und Personen.

Ein neuer Immich-Datenbank-Dump wird über den bestehenden Mechanismus erzeugt. Dateiname, Zeitpunkt, Immich-/Postgres-Version, positive Dateigröße und erfolgreiche Gzip-Integritätsprüfung werden protokolliert. Der Dump enthält keine Bilddateien und ist kein vollständiger Dateisystemsnapshot.

### Ausführung

1. Ein unveränderlich getaggtes und vorab geprüftes DGX-Spark-Kandidatenimage wird ausgerollt.
2. Das tatsächlich laufende Image und `MACHINE_LEARNING_FACE_ROTATIONS=true` werden aus der Live-Konfiguration verifiziert.
3. Es wird noch kein Bestands-Refresh gestartet.
4. Kontrollierte neue Testbilder aus dem geschützten Korpus werden mit mehreren relevanten Winkeln hochgeladen.
5. Der Benutzer prüft Detection, Boxplatzierung, erwartete Personenzuordnung, Duplikate und offensichtliche False Positives in der echten Immich-Oberfläche.
6. Parallel werden Queue-Fehler, ML-Logs, CUDA-Nutzung, Speicher, Latenz und Containerneustarts geprüft.

Der Canary ist nur bestanden, wenn die erwarteten gedrehten Gesichter erscheinen, derselben richtigen Person zugeordnet werden, aufrechte Kontrollbilder nicht schlechter werden, keine doppelten beziehungsweise falsch verbundenen Boxen sichtbar sind und der ML-Container stabil bleibt.

Die Testbilder werden erst nach Sicherung der aggregierten Evidenz auf ausdrückliche Benutzerentscheidung entfernt. Ihre Entfernung ist kein Bestandteil der Kandidatenqualifikation.

## Vollständiger Bestands-Refresh

Der vollständige Refresh erfordert nach bestandenem Canary eine separate ausdrückliche Freigabe. Er verwendet in **Administration > Job Queues > Face Detection** ausschließlich **Refresh**, niemals **Reset**.

Der bestehende Refresh verarbeitet alle Assets, ordnet sicher überlappende Ergebnisse vorhandenen Face-Datensätzen zu, ergänzt neu entdeckte Gesichter und stellt diese automatisch in die Facial-Recognition-Queue. Bestehende, wiedererkannte ML-Gesichter werden dabei nicht neu eingebettet.

Während des Laufs werden mindestens beobachtet:

- aktive, wartende und fehlgeschlagene Face-Detection-Jobs,
- aktive, wartende und fehlgeschlagene Facial-Recognition-Jobs,
- Rate neu erkannter Gesichter und neu angelegter Personen,
- erkennbare Duplikate oder falsche Personenzuordnungen,
- ML-Containerzustand und Restart-Zähler,
- CUDA-Aktivität, Speicherverbrauch und Durchsatz sowie
- Zustand der weiterhin in Scope befindlichen OCR-Funktion des DGX-ML-Containers.

Der Lauf darf pausiert werden. Ein Retry einzelner fehlgeschlagener Assets ist erst nach dokumentierter Ursache zulässig und darf die eingefrorene Kandidatenkonfiguration nicht verändern.

## Abbruch und Recovery

Der Canary oder Bestandslauf wird gestoppt, wenn mindestens eine der folgenden Bedingungen eintritt:

- systematische Box- oder Landmark-Fehler,
- doppelte Gesichter aus mehreren Orientierungen,
- falsche Personenzuordnungen bei den kontrollierten Bildern,
- ein Anstieg offensichtlicher False Positives,
- wiederholte ML- oder Queue-Fehler,
- OOM oder Containerneustarts,
- fehlender finaler CUDA-Nachweis nach der vollständigen Messschleife oder ein nicht erklärter finaler CPU-only-Providerzustand oder
- eine nicht erklärte Abweichung von Modell-, Image- oder Konfigurationsidentität.

Die unmittelbare Reaktion ist:

1. Face-Detection-Queue pausieren,
2. aktuellen Zustand und Fehlerbeleg sichern,
3. `MACHINE_LEARNING_FACE_ROTATIONS=false` setzen,
4. ML-Container mit der ansonsten unveränderten aktuellen Konfiguration neu bereitstellen und
5. Baseline-Detection, Recognition, OCR, CUDA und Restart-Zähler erneut prüfen.

Es findet kein automatischer Datenbank-Restore statt. Ein Restore wird nur nach einer separaten ausdrücklichen Entscheidung ausgeführt. Der Datenbank-Dump schützt Face-/Person-Metadaten, kann aber ohne Snapshot des `profile`-Verzeichnisses bereits entfernte Person-Thumbnails nicht vollständig wiederherstellen. Dieses bewusst akzeptierte Restrisiko ist der Grund für den datenbankfreien Vorabtest und den Live-Canary vor einem Bestands-Refresh.

Ein Recovery darf niemals eine zwischenzeitlich neuere Produktionskonfiguration oder ein neueres Image unbeabsichtigt überschreiben. Vor jeder Wiederbereitstellung wird deshalb der unmittelbar aktuelle Live-Zustand erneut gelesen; das Abschalten der Rotation ist das einzige zulässige Konfigurationsdelta.

## Erfolgskriterien und Terminalstatus

Die Arbeit unterscheidet strikt:

- **implementiert:** Code und automatisierte Tests sind lokal vollständig, aber es existiert keine Bild- oder Live-Evidenz;
- **qualifiziert:** alle harten datenbankfreien Kandidatengates sind bestanden;
- **Canary bestanden:** zusätzlich ist der kontrollierte Live-Upload erfolgreich;
- **adoptiert:** der separat freigegebene Bestands-Refresh ist vollständig abgeschlossen und die Live-Abnahme ist erfolgreich;
- **ungeeignet:** ein gültiger Kandidatenlauf verletzt mindestens ein hartes Gate;
- **ungültig:** Modell, Runtime, Daten, Konfiguration oder Messpfad wurden gegenüber dem eingefrorenen Vergleich unkontrolliert verändert.

Kein früherer Status impliziert automatisch den nächsten. Insbesondere autorisieren diese Spec und ein erfolgreicher Build weder den Produktiv-Canary noch den vollständigen Refresh.

## Referenz

Die fachliche Bewertung von SCRFD, Alternativen und Immich-Discussions befindet sich im begleitenden [Forschungsbericht](../research/2026-08-11-rotationsrobuste-gesichtserkennung.md).
