# DGX-Spark-Design: Deduplizierung rotierter Gesichtstreffer

**Stand:** 12. August 2026

**Status:** Freigegebenes Design; Implementierung noch nicht begonnen

## Ziel

Der DGX-Spark-Rotationsmodus darf dasselbe reale Gesicht nicht gleichzeitig als 0-Grad-Treffer und als gedrehten Treffer an Immich zurückgeben. Erkennt mindestens eine gedrehte Orientierung plausibel dasselbe Gesicht wie der 0-Grad-Lauf, wird genau ein gedrehter Treffer zurückgegeben. Ein 0-Grad-Treffer bleibt nur erhalten, wenn keine gedrehte Erkennung plausibel zu ihm gehört.

## Ursache

Der bestehende Merge ordnet einen gedrehten Treffer nur bei mehr als `0,5` IoU sicher einer 0-Grad-Box zu. Bei gegenseitig enthaltenen Boxmittelpunkten unterdrückt er den gedrehten Treffer. Alle übrigen gedrehten Treffer gelten als unabhängig und werden zusätzlich zur 0-Grad-Box ausgegeben. Eine winkelbedingt verschobene oder anders große Box desselben Gesichts kann dadurch als zweites Gesicht bei Immich ankommen.

## Scope

Geändert wird ausschließlich der interne Merge der bereits zurücktransformierten Face-Detection-Ergebnisse bei aktivem `MACHINE_LEARNING_FACE_ROTATIONS=true`. Die vier Inferenzläufe, Bild- und Koordinatentransformationen, das Recognition-Modell, API- und Serververträge sowie Standardimages bleiben unverändert. Bereits gespeicherte Gesichter und Produktionsdaten werden durch diese Codeänderung nicht bereinigt.

## Merge-Regel

Ein gedrehter Treffer gehört plausibel zu einer 0-Grad-Box, wenn mindestens eine der folgenden Bedingungen erfüllt ist:

1. Die IoU der Boxen ist größer als die bestehende NMS-Schwelle `0,4`.
2. Die Boxen überschneiden sich und der Mittelpunkt mindestens einer Box liegt innerhalb der anderen Box.

Die zweite Bedingung deckt insbesondere winkelbedingt verschobene oder unterschiedlich große Boxen ab. Die notwendige Überschneidung verhindert, dass lediglich aneinandergrenzende Boxen zusammengeführt werden.

Jeder gedrehte Treffer wird höchstens einer 0-Grad-Box zugeordnet. Passt er zu mehreren 0-Grad-Boxen, gewinnt deterministisch die höchste IoU; danach entscheiden Score, feste Winkelreihenfolge und Indizes. Einer 0-Grad-Box dürfen weiterhin Treffer aus mehreren gedrehten Orientierungen zugeordnet werden.

Enthält eine Gruppe mindestens einen Treffer aus 90, 180 oder 270 Grad, wird der 0-Grad-Treffer nicht ausgegeben. Unter den gedrehten Treffern gewinnt der höchste Score; bei Gleichstand entscheiden die geringere absolute Restneigung der Augenlinie und anschließend die feste Winkelreihenfolge. Box, Score und Landmarken stammen vollständig vom Gewinner. Besteht die Gruppe nur aus dem 0-Grad-Treffer, bleibt dieser unverändert erhalten.

Gedrehte Treffer ohne plausible Beziehung zu einer 0-Grad-Box bleiben unabhängige Kandidaten. Ihre bestehende orientierungsübergreifende NMS bleibt erhalten, damit echte nur durch Rotation gefundene Gesichter weiterhin ausgegeben werden.

## Fehlerverhalten

Validierung und Fail-Closed-Verhalten des Rotationsmodus bleiben unverändert. Ungültige Arrays, nicht endliche Werte, Transformationsfehler oder ein fehlgeschlagener Inferenzlauf lassen den gesamten Request fehlschlagen. Es gibt keinen stillen Rückfall auf die 0-Grad-Ausgabe.

## Tests

Ein neuer Regressionstest reproduziert eine verschobene 0-Grad-/Rotationspaarung, die der bisherige Merge als zwei Gesichter ausgibt. Der Test muss vor der Änderung mit zwei Treffern fehlschlagen und danach genau einen Treffer mit Box, Score und Landmarken der gedrehten Erkennung erhalten.

Zusätzliche fokussierte Fälle belegen:

- Ein alleinstehender 0-Grad-Treffer bleibt wertgleich erhalten.
- Räumlich getrennte 0-Grad- und Rotationstreffer bleiben zwei Gesichter.
- Bei mehreren gedrehten Treffern derselben Gruppe gewinnt die bestehende deterministische Qualitätsreihenfolge.
- Ein gedrehter Treffer kann weiterhin nur einer von mehreren 0-Grad-Boxen zugeordnet werden.
- Der deaktivierte Pfad und die vier Inferenzläufe bleiben unverändert.

Die fokussierten Rotationstests sowie Format-, Ruff- und strikte Mypy-Prüfungen für die betroffenen Dateien müssen bestehen. Danach wird der vollständige Machine-Learning-Unit-Gate ausgeführt.

## Betrieb

Diese Änderung erteilt keine Freigabe für Build, Rollout, Face-Detection-Refresh, Facial-Recognition-Reset oder Bereinigung bereits entstandener Duplikate. Solche Schritte benötigen weiterhin eine separate ausdrückliche Freigabe und frische Live-Evidenz.
