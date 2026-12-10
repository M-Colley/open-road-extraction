# Annotation guide for the gold test set T1

The gold test set tests the marking layers on municipal roads, where the automatic labels have no markings. It holds 80 tiles of 512 x 512 px at 8 cm, so each tile shows 41 x 41 m. Sixty tiles come from Zoetermeer and twenty from Winterthur in Switzerland. The protocol is fixed in `docs/preregistration.md` (section "Phase 5: Track B layered road features (H3a to H3c)", subsection "Gold test set T1: annotation protocol") before any annotation.

You draw shapes in Label Studio. Polygons mark areas, and polylines mark the middle of painted lines. `orx gold --stage labels` turns the shapes into five label layers. Surface and crossings are the polygons. Lines, stop lines, and arrows are the bright paint inside the drawn shapes, found by the same image rule as the automatic labels. You therefore draw near the paint, and the program finds its exact pixels.

The first annotator labels all 80 tiles, which takes about 6 to 9 hours. A second annotator labels 16 of them alone, which takes about 1.5 to 2.5 hours. Label Studio stores every submitted tile, so the work can be split into sessions of any length.

## Setup

Do this once per annotator. Both annotators work on the machine that holds the data.

1. Start Label Studio in PowerShell from the repository folder, and keep the window open while you annotate. The first start takes about a minute. Ctrl+C stops it.

   ```powershell
   $env:ORX_DATA_DIR = "D:\orx\data"; uv run orx gold --stage serve --annotator annotator1
   ```

   The command runs Label Studio 1.23.2 with `uvx`. Label Studio listens on this machine only, and its error reports and usage analytics are switched off. The second annotator uses `--annotator annotator2`, which starts a separate instance with its own accounts and projects.

2. Open http://localhost:8080 in Chrome or Edge and sign up with any email address and password. The account exists only in this Label Studio instance.
3. Click Create Project. Name it `T1 annotator1` (or `T1 annotator2`).
4. In the tab Data Import, upload `tasks_annotator1.json` (or `tasks_annotator2.json`) from `D:\orx\data\gold\label_studio`.
5. In the tab Labeling Setup, choose Custom template, open the Code view, replace its text with the contents of `label_config.xml` from the same folder, and click Save.
6. Open the project Settings, then Annotation. Switch on "Use predictions to prelabel tasks" and select the model version `automatic labels`. Save.

The second annotator signs up in the second instance and creates the project `T1 annotator2` with `tasks_annotator2.json`. The two annotators do not see or discuss each other's tiles before both have finished.

## Workflow per tile

1. Click Label All Tasks. Label Studio opens the tiles in a fixed random order.
2. Zoom in with the mouse wheel or the zoom buttons. The brightness and contrast controls help with worn paint.
3. Check the pre-annotation. Dutch tiles show the carriageway of the Dutch base map (Basisregistratie Grootschalige Topografie, BGT) and, on motorway parts, the marking inventory of Rijkswaterstaat (Geografische Areaalregistratie, GDR). Swiss tiles have no pre-annotation.
4. Fix or complete every layer by the rules below.
5. Write a note if a tile has a problem that the rules do not cover, such as a road under construction.
6. Click Submit. Use Update for a tile you open again.

Select a label, then draw. A polygon closes when you click its first point. A polyline ends when you press Esc or double-click its last point. Shift and a click on a segment adds a point. Alt and a click deletes a point. Click a shape to select it, drag its points to move them, and press Delete to remove it. Label Studio shows the hotkey of each label next to its name.

## Labels

| Label | Tool | Layer | Draw |
|---|---|---|---|
| surface | polygon | L0 surface | the carriageway, exactly |
| not surface | polygon | L0 surface | holes in the carriageway, exactly |
| crossing | polygon | L2 crossing | the whole crossing area, exactly |
| arrow | polygon | L4 arrow | loosely around an arrow or a warning triangle |
| other marking | polygon | none | loosely around paint that has no layer |
| line | polyline | L1 line | along the middle of a line up to 20 cm wide |
| wide line | polyline | L1 line | along the middle of a line wider than 20 cm |
| stop line | polyline | L3 stop | along the middle of a stop line |
| give way | polyline | L3 stop | along the middle of a give-way row or line |

### Surface

The surface is the carriageway: every lane for motor vehicles. It includes bus lanes, cycle lanes that only paint separates from the other lanes, tram tracks inside the carriageway, speed humps, level crossings, and shared streets (woonerf). It excludes cycle paths and footways behind a kerb or verge, parking bays and parking lanes, driveways, traffic islands, verges, private yards, and tracks on their own bed. The surface continues under vehicles, tree crowns, and shadows. It stops under bridges and buildings.

Draw each carriageway area as a `surface` polygon. Draw islands and other holes as `not surface` polygons on top. In Dutch tiles, correct the pre-annotation only where the image shows an edge more than about 2 px (16 cm) away, or where a whole area is missing or wrong. In Swiss tiles, apply the same rules to draw the surface yourself.

### Markings

Lines, stop lines, give-way rows, and arrows count on the carriageway and at its edge. The same paint elsewhere, such as on cycle paths, footways, and parking lots, is `other marking`. Crossings count wherever they are.

1. `line`: every longitudinal painted line up to about 20 cm wide. Lane lines, centre lines, edge lines, the lines of cycle and bus lanes, and the lines that bound hatched or filled areas belong here. Solid and dashed lines belong here. Swiss cycle lanes have yellow lines, and they belong here too. Draw one polyline along the middle of the paint, through the gaps of a dashed line, from the first to the last paint or to the tile edge. Draw each line of a double line separately. Place a point wherever the line bends; on curves, every 1 to 2 m (12 to 25 px). Stop the polyline where a vehicle covers the line and continue after it.
2. `wide line`: longitudinal paint wider than about 20 cm, such as the block markings along exits, entries, and turning or bus lanes. Draw it like a line.
3. `stop line`: a solid transverse line where traffic stops, at signals, stop signs, and level crossings. Draw one polyline along its middle.
4. `give way`: a row of give-way triangles (shark teeth), or the dashed transverse give-way line in Switzerland. Draw one polyline along the middle of the row.
5. `crossing`: a pedestrian or cyclist crossing. Zebra crossings (white in the Netherlands, yellow in Switzerland), crossings between two rows of blocks or lines, and cyclist crossings with block rows belong here. Draw the polygon around the whole crossing, including its stripes, blocks, or lines. The crossing continues under vehicles and shadows.
6. `arrow`: a direction arrow, or the elongated triangle that warns of a give-way line ahead. Draw a polygon around the whole symbol with a margin of 2 to 4 px. Keep other paint outside it.
7. `other marking`: paint that has no layer, such as text, numbers, cycle and bus symbols, hatched areas, filled gore areas, parking bay lines, zigzag lines, and the markings off the carriageway named above. Draw a loose polygon around it. The marking layers are not scored inside these polygons, so use them also for paint you cannot assign.

Paint that is not visible, because a vehicle or a tree covers it, is not a marking. Faded paint that you can still see is a marking.

## Export and checks

1. Annotate the first 3 tiles, then export: on the project page, click Export, choose JSON, and save the file as `D:\orx\data\gold\export\annotator1_pilot.json`. Tell Claude. Claude runs `orx gold --stage labels` and sends review images that show the extracted layers. The rest of the tiles start after this check.
2. After the last tile, export again as `D:\orx\data\gold\export\annotator1.json`. The second annotator exports `annotator2.json`.
3. Claude writes the label rasters, the review images, and the agreement table. Tiles with extraction errors go back to the annotator with a list.

## After annotation

The label rasters go to `D:\orx\data\gold\labels`, and the agreement table goes to `results/gold/agreement.csv`. The agreement is pixel IoU and Cohen's kappa per layer on the 16 tiles of both annotators. The gold labels are released under CC BY 4.0. The images carry their own terms: the Dutch tiles are imagery of Publieke Dienstverlening Op de Kaart (PDOK) under CC BY 4.0 ("Beeldmateriaal Nederland"), and the Swiss tiles are SWISSIMAGE 10 cm under the swisstopo open data terms ("© swisstopo").
